import math
import os
from collections.abc import Iterable
from typing import Any
import torch
import torch.nn.functional as F
from torch import nn
from transformers import PretrainedConfig
from vllm.compilation.decorators import support_torch_compile
from vllm.config import CacheConfig, VllmConfig
from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.model_executor.layers.activation import SiluAndMul
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import MergedColumnParallelLinear, QKVParallelLinear, RowParallelLinear
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead, VocabParallelEmbedding
from vllm.sequence import IntermediateTensors
from vllm.v1.attention.backend import AttentionType
from vllm.model_executor.models.interfaces import SupportsLoRA
from vllm.model_executor.models.utils import AutoWeightsLoader, WeightsMapper, extract_layer_index, make_empty_intermediate_tensors_factory, make_layers, maybe_prefix
TAIL, SKIP = (int(os.environ.get('LP_TAIL', '0')), [False, 0])
if TAIL:
    from vllm.lora.layers.base_linear import BaseLinearLayerWithLoRA as _L
    _add = _L._apply_lora_to_output
    _L._apply_lora_to_output = lambda self, x, output: output if SKIP[0] else _add(self, x, output)
IND = int(os.environ.get('LP_IND', '0'))
if IND:
    from vllm.lora.punica_wrapper.punica_gpu import PunicaWrapperGPU as _P
    _shrink = _P.add_shrink

    def _part(self, y, *a, **k):
        r = _shrink(self, y, *a, **k)
        n = y.shape[-1] // 4
        y[..., :SKIP[1] * n] = 0
        y[..., (SKIP[1] + 1) * n:] = 0
        return r
    _P.add_shrink = _part

class OuroMLP(nn.Module):

    def __init__(self, hidden_size: int, intermediate_size: int, hidden_act: str, quant_config: QuantizationConfig | None=None, prefix: str='') -> None:
        super().__init__()
        self.gate_up_proj = MergedColumnParallelLinear(hidden_size, [intermediate_size] * 2, bias=False, quant_config=quant_config, prefix=f'{prefix}.gate_up_proj')
        self.down_proj = RowParallelLinear(intermediate_size, hidden_size, bias=False, quant_config=quant_config, prefix=f'{prefix}.down_proj')
        if hidden_act != 'silu':
            raise ValueError(f'Unsupported activation: {hidden_act}. Only silu is supported for now.')
        self.act_fn = SiluAndMul()

    def forward(self, x):
        gate_up, _ = self.gate_up_proj(x)
        x = self.act_fn(gate_up)
        x, _ = self.down_proj(x)
        return x

class OuroAttention(nn.Module):

    def __init__(self, config: PretrainedConfig, hidden_size: int, num_heads: int, num_kv_heads: int, max_position: int=4096 * 32, cache_config: CacheConfig | None=None, quant_config: QuantizationConfig | None=None, prefix: str='', attn_type: str=AttentionType.DECODER, dual_chunk_attention_config: dict[str, Any] | None=None) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        tp_size = get_tensor_model_parallel_world_size()
        self.total_num_heads = num_heads
        assert self.total_num_heads % tp_size == 0
        self.num_heads = self.total_num_heads // tp_size
        self.total_num_kv_heads = num_kv_heads
        if self.total_num_kv_heads >= tp_size:
            assert self.total_num_kv_heads % tp_size == 0
        else:
            assert tp_size % self.total_num_kv_heads == 0
        self.num_kv_heads = max(1, self.total_num_kv_heads // tp_size)
        self.head_dim = hidden_size // self.total_num_heads
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scaling = self.head_dim ** (-0.5)
        self.dual_chunk_attention_config = dual_chunk_attention_config
        total_ut_steps = getattr(config, 'total_ut_steps', 4)
        total_layers = config.num_hidden_layers
        self.qkv_proj = QKVParallelLinear(hidden_size, self.head_dim, self.total_num_heads, self.total_num_kv_heads, bias=False, quant_config=quant_config, prefix=f'{prefix}.qkv_proj')
        self.o_proj = RowParallelLinear(self.total_num_heads * self.head_dim, hidden_size, bias=False, quant_config=quant_config, prefix=f'{prefix}.o_proj')
        self.rotary_emb = get_rope(self.head_dim, max_position=max_position, rope_parameters=config.rope_parameters, dual_chunk_attention_config=dual_chunk_attention_config)
        self.attn = nn.ModuleList()
        for ut_step in range(total_ut_steps):
            base_layer_idx = extract_layer_index(prefix)
            unique_layer_idx = ut_step * total_layers + base_layer_idx
            unique_prefix = prefix.replace(f'layers.{base_layer_idx}', f'layers.{unique_layer_idx}')
            self.attn.append(Attention(self.num_heads, self.head_dim, self.scaling, num_kv_heads=self.num_kv_heads, cache_config=cache_config, quant_config=quant_config, attn_type=attn_type, prefix=f'{unique_prefix}.attn', **{'layer_idx': unique_layer_idx, 'dual_chunk_attention_config': dual_chunk_attention_config} if dual_chunk_attention_config else {}))

    def forward(self, positions: torch.Tensor, hidden_states: torch.Tensor, current_ut: int) -> torch.Tensor:
        qkv, _ = self.qkv_proj(hidden_states)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        q, k = self.rotary_emb(positions, q, k)
        attn_output = self.attn[current_ut](q, k, v)
        output, _ = self.o_proj(attn_output)
        return output

class OuroDecoderLayer(nn.Module):

    def __init__(self, config: PretrainedConfig, cache_config: CacheConfig | None=None, quant_config: QuantizationConfig | None=None, prefix: str='') -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        dual_chunk_attention_config = getattr(config, 'dual_chunk_attention_config', None)
        if getattr(config, 'is_causal', True):
            attn_type = AttentionType.DECODER
        else:
            attn_type = AttentionType.ENCODER_ONLY
        self.self_attn = OuroAttention(config=config, hidden_size=self.hidden_size, num_heads=config.num_attention_heads, max_position=config.max_position_embeddings, num_kv_heads=config.num_key_value_heads, cache_config=cache_config, quant_config=quant_config, prefix=f'{prefix}.self_attn', attn_type=attn_type, dual_chunk_attention_config=dual_chunk_attention_config)
        self.mlp = OuroMLP(hidden_size=self.hidden_size, intermediate_size=config.intermediate_size, hidden_act=config.hidden_act, quant_config=quant_config, prefix=f'{prefix}.mlp')
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.input_layernorm_2 = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm_2 = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(self, positions: torch.Tensor, hidden_states: torch.Tensor, current_ut: int, residual: torch.Tensor | None=None) -> tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)
        hidden_states = self.self_attn(positions=positions, hidden_states=hidden_states, current_ut=current_ut)
        hidden_states = self.input_layernorm_2(hidden_states)
        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        hidden_states = self.mlp(hidden_states)
        hidden_states = self.post_attention_layernorm_2(hidden_states)
        return (hidden_states, residual)

@support_torch_compile(dynamic_arg_dims={'input_ids': 0, 'positions': -1, 'intermediate_tensors': 0, 'inputs_embeds': 0})
class OuroModel(nn.Module):

    def __init__(self, *, vllm_config: VllmConfig, prefix: str='', decoder_layer_type: type[nn.Module]=OuroDecoderLayer):
        super().__init__()
        config = vllm_config.model_config.hf_config
        cache_config = vllm_config.cache_config
        quant_config = vllm_config.quant_config
        if cache_config.sliding_window is not None and hasattr(config, 'max_window_layers'):
            assert config.max_window_layers == config.num_hidden_layers, 'Sliding window for some but all layers is not supported. This model uses sliding window but `max_window_layers` = {} is less than `num_hidden_layers` = {}. Please open an issue to discuss this feature.'.format(config.max_window_layers, config.num_hidden_layers)
        self.config = config
        self.quant_config = quant_config
        self.vocab_size = config.vocab_size
        self.embed_tokens = VocabParallelEmbedding(config.vocab_size, config.hidden_size, quant_config=quant_config, prefix=f'{prefix}.embed_tokens')
        decoder_layer_type = decoder_layer_type or OuroDecoderLayer
        self.start_layer, self.end_layer, self.layers = make_layers(config.num_hidden_layers, lambda prefix: decoder_layer_type(config=config, cache_config=cache_config, quant_config=quant_config, prefix=prefix), prefix=f'{prefix}.layers')
        self.make_empty_intermediate_tensors = make_empty_intermediate_tensors_factory(['hidden_states', 'residual'], config.hidden_size)
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.early_exit_gate = RowParallelLinear(config.hidden_size, 1, bias=True)
        self.total_ut_steps = getattr(self.config, 'total_ut_steps', 4)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def forward(self, input_ids: torch.Tensor | None, positions: torch.Tensor, intermediate_tensors: IntermediateTensors | None=None, inputs_embeds: torch.Tensor | None=None) -> torch.Tensor | IntermediateTensors:
        if inputs_embeds is not None:
            hidden_states = inputs_embeds
        else:
            hidden_states = self.embed_input_ids(input_ids)
        mod, S = (getattr(self, 'mod', [None])[0], None)
        for current_ut in range(self.total_ut_steps):
            residual, x0 = (None, hidden_states.clone() if mod is not None else None)
            SKIP[1] = current_ut
            SKIP[0] = current_ut < self.total_ut_steps - TAIL if TAIL else False
            for layer in self.layers[self.start_layer:self.end_layer]:
                hidden_states, residual = layer(positions, hidden_states, current_ut, residual)
            hidden_states, _ = self.norm(hidden_states, residual)
            if mod is not None:
                hidden_states, S = mod(x0, hidden_states, S)
        return hidden_states

class OuroForCausalLM(nn.Module, SupportsLoRA):
    hf_to_vllm_mapper = WeightsMapper(orig_to_new_stacked={'.q_proj': ('.qkv_proj', 'q'), '.k_proj': ('.qkv_proj', 'k'), '.v_proj': ('.qkv_proj', 'v'), '.gate_proj': ('.gate_up_proj', 0), '.up_proj': ('.gate_up_proj', 1)})
    packed_modules_mapping = {'qkv_proj': ['q_proj', 'k_proj', 'v_proj'], 'gate_up_proj': ['gate_proj', 'up_proj']}

    def __init__(self, *, vllm_config: VllmConfig, prefix: str=''):
        super().__init__()
        config = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config
        self.config = config
        self.quant_config = quant_config
        self.model = OuroModel(vllm_config=vllm_config, prefix=maybe_prefix(prefix, 'model'))
        if config.tie_word_embeddings:
            self.lm_head = self.model.embed_tokens
        else:
            self.lm_head = ParallelLMHead(config.vocab_size, config.hidden_size, quant_config=quant_config, prefix=maybe_prefix(prefix, 'lm_head'))
        self.logits_processor = LogitsProcessor(config.vocab_size)
        self.make_empty_intermediate_tensors = self.model.make_empty_intermediate_tensors

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def forward(self, input_ids: torch.Tensor | None, positions: torch.Tensor, intermediate_tensors: IntermediateTensors | None=None, inputs_embeds: torch.Tensor | None=None) -> torch.Tensor | IntermediateTensors:
        hidden_states = self.model(input_ids, positions, intermediate_tensors, inputs_embeds)
        return hidden_states

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        logits = self.logits_processor(self.lm_head, hidden_states)
        return logits

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loader = AutoWeightsLoader(self, skip_prefixes=['lm_head.'] if self.config.tie_word_embeddings else None)
        done = loader.load_weights(weights, mapper=self.hf_to_vllm_mapper)
        if os.environ.get('LP_VR'):
            self.vectors(os.environ['LP_VR'])
        if os.environ.get('LP_RD'):
            import h1
            M = h1.Mod(self.config.hidden_size, h1.CLIP[self.config.num_hidden_layers]).to(self.lm_head.weight.device).float()
            with torch.no_grad():
                [p.copy_(s) for p, s in zip(M.parameters(), torch.load(os.environ['LP_RD'], weights_only=False)[0], strict=True)]
            self.model.mod = [M.requires_grad_(False)]
        return done

    @torch.no_grad()
    def vectors(self, pt):
        import h1
        S = torch.load(pt, weights_only=False)[0]
        dev, dt = (self.lm_head.weight.device, self.lm_head.weight.dtype)
        L, n = (self.model.layers, len(h1.NAMES))
        assert len(S) == 2 * n * len(L)
        o = [S[2 * j + 1].numel() for j in range(n)]
        g = torch.Generator().manual_seed(0)
        i, r = (max(o), h1.RANK)
        A, B = [torch.empty(a, b).uniform_(-math.sqrt(6 / b), math.sqrt(6 / b), generator=g).to(dev) for a, b in ((r, i), (i, r))]
        A = A.to(dt)

        def wrap(p, k, J):
            w = torch.cat([(S[k + 2 * j + 1].to(dev)[:, None] * S[k + 2 * j].to(dev)[None] * B[:o[j]]).to(dt) for j in J])
            f = p.forward

            def new(x, *a, **q):
                y = f(x, *a, **q)
                z = F.linear(F.linear(x, A[:, :x.shape[-1]]), w)
                return (y[0] + z, *y[1:]) if isinstance(y, tuple) else y + z
            p.forward = new
        for u, l in enumerate(L):
            k = 2 * n * u
            (wrap(l.self_attn.qkv_proj, k, (0, 1, 2)), wrap(l.self_attn.o_proj, k, (3,)))
            (wrap(l.mlp.gate_up_proj, k, (4, 5)), wrap(l.mlp.down_proj, k, (6,)))
