import math
import time
import torch
from core import Core, left_pad

class Engine:

    def __init__(self, model_dir, device='cuda', dtype=torch.bfloat16, kv_token_budget=None, log=print):
        self.dev, self.dtype, self.log = (device, dtype, log)
        self.m = Core.load(model_dir, dtype=dtype, device=device)
        c = self.m.c
        per_tok = 2 * c['num_key_value_heads'] * c['head_dim'] * self.m.n_layers * self.m.n_loops * torch.finfo(dtype).bits // 8
        if kv_token_budget is None:
            import os
            env = os.environ.get('LP_KV_TOKENS')
            kv_token_budget = int(env) if env else 4096 if device == 'cpu' else int(0.55 * 80 * 2 ** 30 / per_tok)
            if device != 'cpu' and kv_token_budget * per_tok > 0.8 * torch.cuda.mem_get_info()[0]:
                raise SystemExit(f"engine: KV budget {kv_token_budget} tokens does not fit this GPU's free memory")
        self.kv_token_budget = kv_token_budget
        self.log(f'engine: {model_dir} loops={self.m.n_loops} layers={self.m.n_layers} kv/token={per_tok / 2 ** 20:.2f} MiB token budget={kv_token_budget}')

    def batches(self, prompts, max_new, unit=1, max_rows=1024):
        units = [list(range(i, i + unit)) for i in range(0, len(prompts), unit)]
        units.sort(key=lambda u: -max((len(prompts[i]) for i in u)))
        cur, cur_len, out = ([], 0, [])
        for u in units:
            L = max(cur_len, max((len(prompts[i]) for i in u)))
            rows = len(cur) + len(u)
            if cur and (rows * (L + max_new) > self.kv_token_budget or rows > max_rows):
                out.append(cur)
                cur, L = ([], max((len(prompts[i]) for i in u)))
            cur += u
            cur_len = L
        if cur:
            out.append(cur)
        return out

    @torch.no_grad()
    def generate(self, prompts, max_new, chooser, loops_needed, stop_ids, stop_tokens_extra=(), unit=1, n_loops=None, progress_every=0):
        m = self.m
        if n_loops is not None and n_loops != m.n_loops:
            saved = m.n_loops
            m.n_loops = n_loops
        else:
            saved = None
        try:
            stop = set(stop_ids) | set(stop_tokens_extra)
            stop_t = torch.tensor(sorted(stop), device=self.dev)
            res = [None] * len(prompts)
            t0, done_rows = (time.time(), 0)
            for bi, idx in enumerate(self.batches(prompts, max_new, unit=unit)):
                ids, ok, pos = left_pad([prompts[i] for i in idx], 0)
                ids, ok, pos = (ids.to(self.dev), ok.to(self.dev), pos.to(self.dev))
                B, T = ids.shape
                cache = m.new_cache(B, T + max_new, self.dev, self.dtype)
                key_ok = torch.zeros(B, T + max_new, dtype=torch.bool, device=self.dev)
                key_ok[:, :T] = ok
                hs, _ = m.step(ids, pos, cache, 0, key_ok[:, :T])
                nxt_pos = pos[:, -1] + 1
                out = torch.zeros(B, max_new, dtype=torch.long, device=self.dev)
                live = torch.ones(B, dtype=torch.bool, device=self.dev)
                n_new = torch.zeros(B, dtype=torch.long, device=self.dev)
                stopped = torch.zeros(B, dtype=torch.bool, device=self.dev)
                for s in range(max_new):
                    lg = {k: m.lm_head(hs[k - 1][:, -1]).float() for k in loops_needed}
                    tok = chooser({'logits': lg, 'step': s, 'rows': idx, 'live': live, 'out': out, 'n_new': n_new})
                    tok = torch.where(live, tok, torch.zeros_like(tok))
                    out[:, s] = tok
                    n_new += live.long()
                    is_stop = torch.isin(tok, stop_t) & live
                    stopped |= is_stop
                    live = live & ~is_stop
                    if s == max_new - 1 or not bool(live.any()):
                        break
                    key_ok[:, T + s] = True
                    hs, _ = m.step(tok[:, None], nxt_pos[:, None], cache, T + s, key_ok[:, :T + s + 1])
                    nxt_pos = nxt_pos + 1
                out, n_new, stopped = (out.cpu(), n_new.cpu(), stopped.cpu().tolist())
                for j, i in enumerate(idx):
                    res[i] = {'ids': out[j, :n_new[j]].tolist(), 'finish': 'stop' if stopped[j] else 'length', 'n_new': int(n_new[j])}
                done_rows += len(idx)
                if progress_every and (bi + 1) % progress_every == 0:
                    self.log(f'  gen {done_rows}/{len(prompts)} rows, {time.time() - t0:.0f}s')
                del cache
            return res
        finally:
            if saved is not None:
                m.n_loops = saved

    @torch.no_grad()
    def score(self, items, max_rows=512):
        m = self.m
        from core import exit_pdf
        order = sorted(range(len(items)), key=lambda i: -(len(items[i][0]) + len(items[i][1])))
        res = [None] * len(items)
        k = 0
        while k < len(order):
            L = len(items[order[k]][0]) + len(items[order[k]][1])
            rows = max(1, min(max_rows, self.kv_token_budget // max(L, 1)))
            idx = order[k:k + rows]
            k += rows
            seqs = [items[i][0] + items[i][1] for i in idx]
            ids, ok, pos = left_pad(seqs, 0)
            ids, ok, pos = (ids.to(self.dev), ok.to(self.dev), pos.to(self.dev))
            B, T = ids.shape
            cache = m.new_cache(B, T, self.dev, self.dtype)
            hs, gl = m.step(ids, pos, cache, 0, ok)
            pdf = exit_pdf(gl)
            rr, cc, tt = ([], [], [])
            for b, i in enumerate(idx):
                a = items[i][1]
                for j, t in enumerate(a):
                    rr.append(b)
                    cc.append(T - len(a) + j - 1)
                    tt.append(t)
            rr_t, cc_t, tt_t = (torch.tensor(x, device=self.dev) for x in (rr, cc, tt))
            per_loop = []
            for u in range(m.n_loops):
                lp = torch.log_softmax(m.lm_head(hs[u][rr_t, cc_t]).float(), -1)
                per_loop.append(lp.gather(-1, tt_t[:, None]).squeeze(-1))
            per_loop = torch.stack(per_loop, -1).cpu()
            pdf_tok = pdf[rr_t, cc_t].cpu()
            p = 0
            for b, i in enumerate(idx):
                n = len(items[i][1])
                if n == 0:
                    res[i] = {'lp': [float('nan')] * m.n_loops, 'pdf': [float('nan')] * m.n_loops}
                else:
                    res[i] = {'lp': per_loop[p:p + n].mean(0).tolist(), 'pdf': pdf_tok[p:p + n].mean(0).tolist()}
                p += n
            del cache
        return res
