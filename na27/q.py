import glob, json, os, time
import v
import h1
from h1 import log

def main():
    from vllm import LLM, SamplingParams, TokensPrompt
    from vllm.lora.request import LoRARequest
    from vllm.model_executor.models import ModelRegistry
    f = lambda a: a.partition('@')[0] + (f"_x{a.partition('@')[2]}" if '@' in a else '')
    tok, E, P, stop = v.questions()
    J, ad = ([], {})
    for g in os.environ['LP_SWAP'].split():
        s, B, T = g.split('|')
        for b in B.split(','):
            r = [x for d in os.environ['LP_RAW'].split(':') for x in glob.glob(f'{d}/{f(b)}_{s}_4.json')]
            if not r:
                log(f'{b} {s}: no answers yet')
                continue
            R, C = (json.load(open(r[0])), {})
            for i, t in enumerate(R):
                k, w = (len(t), '')
                while k and '####' not in w:
                    k -= 1
                    w = tok.decode(t[k:])
                if '####' in w:
                    C[i] = P[s][i] + t[:k] + tok(w[:w.index('####')].rstrip() + '\nThe answer is:', add_special_tokens=False)['input_ids']
            J += [(s, b, a, C) for a in T.split(',') if not os.path.exists(f'{v.K}/swap-{f(b)}-{f(a)}_{s}.jsonl')]
    for *_, a, _ in J:
        n, _, c = a.partition('@')
        if n != 'base' and a not in ad:
            ad[a] = LoRARequest(f(a), len(ad) + 1, v.export(os.path.join(v.SRC, 'big/ouro14', n + '.pt'), n, float(c or 1)))
    if not J:
        return log('nothing to do')
    ModelRegistry.register_model('OuroForCausalLM', 'ouro_m:OuroForCausalLM')
    m = LLM(model=v.MD, trust_remote_code=True, dtype='bfloat16', seed=0, max_model_len=3584, max_num_seqs=int(os.environ.get('LP_SEQS', '256')), enforce_eager=True, attention_backend='FLASH_ATTN', kv_cache_memory_bytes=int(float(os.environ.get('LP_KV', '40')) * 1000000000.0), gpu_memory_utilization=float(os.environ.get('LP_VMEM', '0.27')), enable_prefix_caching=False, generation_config='vllm', enable_lora=bool(ad), **{'max_loras': min(4, len(ad)), 'max_cpu_loras': 16, 'max_lora_rank': 16} if ad else {})
    q = SamplingParams(temperature=0, max_tokens=48, stop_token_ids=sorted(stop), repetition_penalty=1.0, detokenize=False)
    for s, b, a, C in J:
        t0, I = (time.time(), sorted(C))
        O = m.generate([TokensPrompt(prompt_token_ids=C[i]) for i in I], q, lora_request=ad.get(a), use_tqdm=False)
        x = f'{v.K}/swap-{f(b)}-{f(a)}_{s}.jsonl'
        with open(x + '.tmp', 'w') as g:
            g.write(''.join((json.dumps({'i': i, 'gold': E[s][i][1], 'tail': tok.decode([t for t in o.outputs[0].token_ids if t != tok.eos_token_id])}, ensure_ascii=False) + '\n' for i, o in zip(I, O))))
        os.replace(x + '.tmp', x)
        log(f'{s} body {b} tail {a}: {len(I)} of {len(P[s])}, {time.time() - t0:.0f}s')
if __name__ == '__main__':
    main()
