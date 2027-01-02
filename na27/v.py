import json, os, re, sys, time
os.environ['VLLM_ENABLE_V1_MULTIPROCESSING'] = '0'
import torch
import h1
from h1 import CAP, HEAD, STOPS, log
SIZE = os.environ.get('LP_MODEL', 'ouro14')
ALT = '' if SIZE == 'ouro14' else SIZE
SRC, MD, K, RAW = (os.environ['LP_SRC'], os.path.join(h1.BASE, 'models', SIZE), os.path.join(h1.OUT, 'k', SIZE), os.path.join(h1.OUT, 'raw', ALT).rstrip('/'))
TAIL = lambda n: 2 if n.startswith('tail2') else int(n.startswith(('tail', 'tu-tail')))
IND = lambda n: n.startswith('ind')
VR = lambda n: bool(re.match('(tu-)?v[rd](lr|[-_])', n))
RD = lambda n: n.startswith('rd')
LOOPS = int(os.environ.get('LP_LOOPS', '4'))
LIM, CUT = (int(os.environ.get('LP_LIMIT', '0')), int(os.environ.get('LP_CAP', '99999')))

def jobs():
    for j in os.environ['LP_JOBS'].split():
        a, _, s = j.partition(':')
        n, _, c = a.partition('@')
        pt = os.path.join(SRC, 'big', SIZE, n + '.pt')
        if n != 'base' and (not os.path.exists(pt)):
            log(f'{n}: no adapter yet')
            continue
        for x in (s or 'mdev+dev').split('+'):
            yield (n, float(c or 1), pt, x, f"{n}{('' if (c or '1') == '1' else '_x' + c)}_{x}_{LOOPS}")

def questions():
    from transformers import AutoTokenizer
    os.makedirs(os.path.join(h1.OUT, 'big'), exist_ok=True)
    os.makedirs(K, exist_ok=True)
    os.makedirs(RAW, exist_ok=True)
    c = os.path.join(h1.OUT, 'big', f'train_{LIM}.pt')
    if not os.path.exists(c):
        os.symlink(os.path.join(SRC, 'big', f'train_{LIM}.pt'), c)
    tok = AutoTokenizer.from_pretrained(MD, trust_remote_code=True)
    _, E = h1.data(tok, LIM)
    P = {s: [tok(HEAD.format(q=q) + " Let's think step by step.", add_special_tokens=False)['input_ids'] for q, _ in v] for s, v in E.items()}
    stop = {tok.eos_token_id} | {i for t, i in tok.get_vocab().items() if any((s in tok.decode([i]) for s in STOPS))}
    return (tok, E, P, stop)

def export(pt, n, c):
    from safetensors.torch import save_file
    d = os.path.join(h1.OUT, 'big', f"{ALT and ALT + '-'}{n}_x{c:g}")
    os.makedirs(d, exist_ok=True)
    S = torch.load(pt, weights_only=False)[0]
    r, t, L = (S[0].shape[0], {}, len(S) // (2 * len(h1.NAMES)))
    for i in range(L):
        for j, m in enumerate(h1.NAMES):
            k = 2 * (i * len(h1.NAMES) + j)
            p = f"base_model.model.model.layers.{i}.{('self_attn' if j < 4 else 'mlp')}.{m}.lora_"
            t[p + 'A.weight'], t[p + 'B.weight'] = (S[k].contiguous(), S[k + 1].contiguous())
    save_file(t, os.path.join(d, 'adapter_model.safetensors'))
    json.dump({'peft_type': 'LORA', 'task_type': 'CAUSAL_LM', 'r': r, 'lora_alpha': 2 * c * r, 'target_modules': list(h1.NAMES), 'bias': 'none', 'lora_dropout': 0.0, 'fan_in_fan_out': False}, open(os.path.join(d, 'adapter_config.json'), 'w'))
    return d

def main_write():
    from vllm import LLM, SamplingParams, TokensPrompt
    from vllm.lora.request import LoRARequest
    from vllm.model_executor.models import ModelRegistry
    J = [j for j in jobs() if not os.path.exists(f'{K}/{j[4]}.jsonl') and (not os.path.exists(f'{RAW}/{j[4]}.json'))]
    if not J:
        return log('nothing to write')
    assert len({(TAIL(j[0]), IND(j[0]), (VR(j[0]) or RD(j[0])) and j[0]) for j in J}) == 1 and (not ((VR(J[0][0]) or RD(J[0][0])) and any((j[1] != 1 for j in J)))), 'one kind per engine'
    os.environ['LP_VR'] = J[0][2] if VR(J[0][0]) else ''
    os.environ['LP_RD'] = J[0][2] if RD(J[0][0]) else ''
    os.environ['LP_TAIL'], os.environ['LP_IND'] = (str(TAIL(J[0][0])), str(int(IND(J[0][0]))))
    tok, E, P, stop = questions()
    ModelRegistry.register_model('OuroForCausalLM', 'ouro_m:OuroForCausalLM')
    ad = {}
    for n, c, pt, _, _ in J:
        if n != 'base' and (not VR(n)) and (not RD(n)) and ((n, c) not in ad):
            ad[n, c] = LoRARequest(f'{n}_x{c:g}', len(ad) + 1, export(pt, n, c))
    m = LLM(model=MD, trust_remote_code=True, dtype='bfloat16', seed=0, max_model_len=int(os.environ.get('LP_LEN', '3584')), max_num_seqs=int(os.environ.get('LP_SEQS', '256')), enforce_eager=True, attention_backend='FLASH_ATTN', kv_cache_memory_bytes=int(float(os.environ.get('LP_KV', '60')) * 1000000000.0), gpu_memory_utilization=float(os.environ.get('LP_VMEM', '0.4')), enable_prefix_caching=False, generation_config='vllm', hf_overrides={'total_ut_steps': LOOPS}, enable_lora=bool(ad), **{'max_loras': min(4, len(ad)), 'max_cpu_loras': 16, 'max_lora_rank': 16} if ad else {})
    for n, c, pt, s, f in J:
        t0 = time.time()
        q = SamplingParams(temperature=0, max_tokens=min(CUT, CAP[s]), stop_token_ids=sorted(stop), repetition_penalty=1.0, detokenize=False)
        O = m.generate([TokensPrompt(prompt_token_ids=p) for p in P[s]], q, lora_request=ad.get((n, c)), use_tqdm=False)
        R = [list(o.outputs[0].token_ids) for o in O]
        N = sum(map(len, R))
        json.dump(R, open(f'{RAW}/{f}.tmp', 'w'))
        os.replace(f'{RAW}/{f}.tmp', f'{RAW}/{f}.json')
        log(f'{f}: {len(R)} answers, {N / len(R):.0f} tokens on average, {time.time() - t0:.0f}s, {N / (time.time() - t0):.0f} tokens/s')

@torch.no_grad()
def main_check():
    J = [j for j in jobs() if os.path.exists(f'{RAW}/{j[4]}.json') and (not os.path.exists(f'{K}/{j[4]}.jsonl'))]
    if not J:
        return log('nothing to check')
    tok, E, P, stop = questions()
    m = h1.Core.load(MD, dtype=torch.bfloat16, device=h1.DEV, n_loops=LOOPS)
    m.requires_grad_(False)
    assert len({(VR(j[0]), RD(j[0])) for j in J}) == 1
    ctx, par = h1.add(m, 0, VR(J[0][0]), RD(J[0][0]))
    m.requires_grad_(False)
    zero, bad = ([torch.zeros_like(p) for p in par], [])
    for n, c, pt, s, f in J:
        ctx['tail'], ctx['ind'] = (TAIL(n), IND(n))
        S = zero if n == 'base' else torch.load(pt, weights_only=False)[0]
        [p.copy_(x) for p, x in zip(par, S)]
        for x in m.modules():
            if isinstance(x, h1.Lora):
                x.scale = 2.0 * c
        R = json.load(open(f'{RAW}/{f}.json'))
        b, t = h1.off(m, ctx, P[s], R)
        log(f'{f}: off the one-pass choice {b}/{t}')
        if b > 0.003 * t:
            bad.append(f)
            continue
        with open(f'{K}/{f}.tmp', 'w') as g:
            g.write(''.join((json.dumps({'i': i, 'gold': g_, 'text': tok.decode([t for t in r if t != tok.eos_token_id], skip_special_tokens=True), 'n': len(r), 'end': bool(r) and r[-1] in stop, **({'off': [b, t]} if i == 0 else {})}, ensure_ascii=False) + '\n' for i, ((_, g_), r) in enumerate(zip(E[s], R)))))
        os.replace(f'{K}/{f}.tmp', f'{K}/{f}.jsonl')
    if bad:
        raise SystemExit(f'not the top choice: {bad}')
if __name__ == '__main__':
    main_write() if sys.argv[1] == 'write' else main_check()
