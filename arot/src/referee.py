"""Self-play có trọng tài là trí nhớ. Một (bộ dữ liệu, cấu hình) mỗi lần chạy. Xuất phát từ SFT, không dùng DiSPaT.

Mỗi vòng:
  1. model hiện tại viết lại vài ô của hàng thật, đúng token như lúc SFT và lúc chấm (ô chữ dài: giữ đầu ô, viết tiếp tối đa --tail token)
  2. trọng tài = khoảng cách tới các hàng train gần nhất (không học gì). xa = tỉ lệ hàng train có khoảng cách nhỏ hơn.
     Điểm mù = hàng giả xa hơn hàng gốc mà model vẫn thấy bình thường hơn mức Q(xa); Q = phân vị (tối đa 98%) NLL của chính các ô đó trên hàng thật GIỮ RIÊNG
  3. train: loss = NLL mỗi token của hàng thật + lam . trung bình max(0, Q(xa) - NLL mỗi token của phần viết lại). Tới mức Q là hết lực.
Giữ riêng một phần hàng train: không dùng trong self-play (SFT thì đã thấy), để đặt ngưỡng đẩy, lấy thang điểm và phát hiện học thuộc.

Chấm: NLL của model và khoảng cách trí nhớ. File .npz lưu cả hai cho mọi vòng; referee_report.py thử các cách cộng, không cần train lại.
Nhãn test chỉ dùng để tính AUC khi in ra, không ảnh hưởng tới việc train.
"""
import argparse
import json
import os
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import common as C
from knn import Neighbours, spread, text as as_text
from open_book import TOKENS, Rows, auc, groups, score, token_nll

KS = (1, 5, 20)
SENDER = re.compile(r"^(From|Reply-To|Organization|Sender|Nntp-Posting-Host)\s?:.*$", re.M | re.I)  # dòng ghi người gửi: cùng người ở train và test thì trí nhớ "gần" nhờ lộ danh tính, không nhờ nội dung


class TextMemory:
    """Trí nhớ cho bảng có cột văn bản: 1 - cosine TF-IDF trên chữ của cả hàng."""

    def __init__(self, df, k):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.k, self.v = min(k, len(df) - 1), TfidfVectorizer(sublinear_tf=True, stop_words="english", min_df=2)
        self.M = self.v.fit_transform(self.join(df)).T.tocsr()

    @staticmethod
    def join(df):
        return [SENDER.sub(" ", " ".join(as_text(v) for v in r)) for r in df.itertuples(index=False, name=None)]

    def nearest(self, df, skip=None, each=True):
        Q, out = self.v.transform(self.join(df)), []
        for a in range(0, Q.shape[0], 256):
            s = (Q[a:a + 256] @ self.M).toarray().astype(np.float32)
            if skip is not None:
                s[np.arange(len(s)), np.asarray(skip[a:a + 256])] = -1
            out.append(1 - -np.sort(-np.partition(s, -self.k, 1)[:, -self.k:], 1))
        return np.concatenate(out).astype(float), None


def row_nll(net, R, items, spans, dev):
    """NLL trung bình mỗi token trên phần được viết lại. spans[i]: {cột: (đầu, cuối)} tính theo token của ô; cuối = None: tới hết ô, gồm cả dấu kết thúc ô."""
    b = R.batch([(c, o, None) for c, o in items], dev)
    v, r, _ = token_nll(net, b)
    col = b[2].cpu().numpy()
    w = np.zeros(col.shape, np.float32)
    for i, (cells, _) in enumerate(items):
        for c, (s, e) in spans[i].items():
            at = np.flatnonzero(col[i] == c)
            w[i, at[s:len(at) if e is None else e]] = 1
    w = torch.from_numpy(w).to(dev)[b[2] >= 0]
    z = torch.zeros(len(items), device=dev)
    return z.index_add(0, r, v * w) / z.index_add(0, r, w).clamp(min=1)


@torch.no_grad()
def nll_all(net, R, cells, order, spans, dev):
    net.eval()
    v = np.zeros(len(cells))
    for g in groups(R, np.argsort([-sum(map(len, c)) for c in cells], kind="stable").tolist(), cells, None):
        v[g] = row_nll(net, R, [(cells[i], order[i]) for i in g], [spans[i] for i in g], dev).double().cpu().numpy()
    return v


@torch.no_grad()
def write(net, R, origin, order, n_new, longest, text, tail, tok, dev, rng):
    """Viết lại n_new cột cuối theo thứ tự của từng hàng. Ô chữ: giữ 25-75% đầu ô, viết tiếp tối đa `tail` token rồi kết thúc ô ở đó."""
    net.eval()
    net.config.use_cache = True
    fake, pad, cut, n = [list(R.cells[i]) for i in origin], tok.eos_token_id, 0, 0
    sf, sr = [{} for _ in origin], [{} for _ in origin]  # phần viết lại trên hàng giả và phần tương ứng trên hàng thật
    for t in range(R.C - n_new, R.C):
        seqs, tops = [], []
        for i, f in enumerate(fake):
            c, s = order[i][t], []
            for q in order[i][:t]:
                s += R.names[q] + list(f[q]) + [R.comma]
            keep = int(len(f[c]) * rng.uniform(.25, .75)) if c in text else 0
            sf[i][c], tops = (keep, None), tops + [min(tail, longest[c] - keep) if c in text else longest[c] + 2]
            seqs.append(s + R.names[c] + list(f[c][:keep]))
        long = np.array([order[i][t] in text for i in range(len(fake))])
        idx = np.lexsort(([len(s) for s in seqs], long))  # ô chữ và ô thường đi riêng nhóm: ô chữ không dừng ở dấu phẩy
        a = 0
        while a < len(idx):
            b = a + 1
            while b < len(idx) and long[idx[b]] == long[idx[a]] and (b - a + 1) * (len(seqs[idx[b]]) + max(tops)) <= TOKENS:
                b += 1
            J, a = idx[a:b], b
            L, top = max(len(seqs[i]) for i in J), max(1, max(tops[i] for i in J))
            ids = torch.tensor([[pad] * (L - len(seqs[i])) + seqs[i] for i in J], device=dev)
            att = torch.tensor([[0] * (L - len(seqs[i])) + [1] * len(seqs[i]) for i in J], device=dev)
            with torch.autocast(dev.type, torch.bfloat16):
                g = net.generate(input_ids=ids, attention_mask=att, do_sample=True, temperature=1.0, top_k=0, top_p=1.0, max_new_tokens=top,
                                 eos_token_id=[R.eos] if long[J[0]] else [R.comma, R.eos], pad_token_id=pad)[:, L:].tolist()
            for i, s in zip(J, g):
                c = order[i][t]
                keep, lim = sf[i][c][0], max(1, tops[i])
                end = next((k for k, x in enumerate(s) if x in (R.comma, R.eos)), None) if c not in text else next((k for k, x in enumerate(s) if x == R.eos), None)
                new = s[:end][:lim]
                if c in text:
                    for q in R.names if R.C > 1 else ():  # model viết sang cột kế tiếp thì cắt ở đó
                        e = next((k for k in range(len(new)) if new[k:k + len(q)] == q), None)
                        new = new if e is None else new[:max(0, e - 1)]
                    if not new:
                        new = list(R.cells[origin[i]][c][keep:keep + 1]) or [R.comma]
                    fake[i][c] = list(R.cells[origin[i]][c][:keep]) + new
                    sf[i][c], sr[i][c] = (keep, keep + len(new)), (keep, keep + min(lim, max(1, len(R.cells[origin[i]][c]) - keep)))
                else:
                    cut, n = cut + (end is None), n + 1
                    fake[i][c] = new[:longest[c]]
                    sf[i][c] = sr[i][c] = (0, None)
    net.config.use_cache = False
    return fake, sf, sr, cut / max(1, n)


def main():
    p = argparse.ArgumentParser()
    for q in ("sft", "dataset", "data_dir", "out", "name"):
        p.add_argument("--" + q, required=True)
    for q, t, v in (("lr", float, 5e-5), ("lam", float, 1.0), ("rounds", int, 4), ("steps", int, 500), ("batch_size", int, 8), ("n_new", int, 4), ("tail", int, 64),
                    ("n_fake", int, 2000), ("n_perm", int, 21), ("n_perm_mid", int, 21), ("seed", int, 42)):
        p.add_argument("--" + q, type=t, default=v)
    a = p.parse_args()
    from transformers import AutoModelForCausalLM
    dev, out, t0 = C.device(), Path(a.out), time.time()
    out.mkdir(parents=True, exist_ok=True)
    C.set_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    say = lambda *x: print(f"[{a.name} {time.time() - t0:.0f}s]", *x, flush=True)  # noqa: E731
    log = open(out / f"{a.name}.jsonl", "w", encoding="utf-8")

    def rec(**q):
        log.write(json.dumps({k: float(f"{v:.5g}") if isinstance(v, float) else v for k, v in q.items()}, ensure_ascii=False) + "\n")
        log.flush()

    m = C.load_anollm(a.sft, a.dataset)
    tok, textual = m.tokenizer, list(m.textual_columns)
    m.model = None
    net = AutoModelForCausalLM.from_pretrained(a.sft, torch_dtype=torch.bfloat16).to(dev)  # bf16 như code gốc: fp32 với cùng lr thì học thuộc (AT.35)
    net.config.use_cache = False
    Xtr, Xte, _, yte = C.load_split(a.dataset, a.data_dir)
    cols, n = list(Xtr.columns), len(Xtr)
    text = [cols.index(c) for c in textual]
    R, T = Rows(m, Xtr), Rows(m, Xte)
    near = TextMemory(Xtr, max(KS)) if text else Neighbours(Xtr, textual, dev, max(KS))
    dist = lambda df, skip=None: near.nearest(df, skip, each=True)[0]  # noqa: E731
    loo, dte = dist(Xtr, np.arange(n)), dist(Xte)
    at = lambda d, k: d[:, :k].mean(1)  # noqa: E731
    line = np.sort(np.round(at(loo, 5), 6))
    rank = lambda d: (np.searchsorted(line, np.round(d, 6), "left") + np.searchsorted(line, np.round(d, 6), "right")) / (2 * len(line))  # noqa: E731

    mix = rng.permutation(n)
    n_held = min(max(n // 5, min(60, n // 3)), 1500)
    held, learn = mix[:n_held], mix[n_held:]
    ref, seen = held[:500], learn[:500]  # hàng lấy thang điểm, và hàng self-play có học để so xem có học thuộc không
    g0 = np.random.default_rng(C.PERM_SEED)
    perms = [g0.permutation(R.C) for _ in range(a.n_perm if R.C > 1 else 1)]
    longest = [max(len(c[j]) for c in R.cells) for j in range(R.C)]
    n_new = max(1, min(a.n_new, R.C - 1))
    num = [j for j, c in enumerate(cols) if str(Xtr[c].dtype).startswith(("float", "int", "uint"))]
    known = [set(Xtr.iloc[:, j].astype(str).str.strip()) for j in range(R.C)]
    S, hist, clock = {}, [], dict(viết=0.0, train=0.0, chấm=0.0)
    say(f"{a.dataset}: {n} hàng train ({n_held} giữ riêng), {len(Xte)} hàng test, {int(yte.sum())} bất thường, {R.C} cột ({len(text)} cột chữ). lr {a.lr:g}, lam {a.lam:g}, {a.rounds} vòng x {a.steps} bước, {len(perms)} thứ tự cột")
    say(f"trí nhớ một mình: AUC " + ", ".join(f"{k} hàng xóm {auc(yte, at(dte, k)):.1f}" for k in KS))

    def grade(r):
        net.eval()
        t1, cache = time.time(), out / "cache" / f"{a.dataset}_sft_{len(perms)}_{a.n_perm_mid}_{len(Xte)}.npz"
        few, more = perms[:a.n_perm_mid], perms[a.n_perm_mid:] if r in (0, a.rounds) else []  # SFT và vòng cuối chấm đủ số thứ tự cột như bài; vòng giữa chấm ít hơn cho nhanh
        col = None
        if r == 0 and cache.exists():  # cùng bộ thì SFT, thứ tự cột và hàng đều như nhau: dùng lại điểm của cấu hình khác
            z = np.load(cache)
            e, f, h, em, fm, col = (z[k] for k in ("e", "f", "h", "em", "fm", "col"))
            say("dùng lại điểm SFT đã chấm")
        else:
            both, share = [], len(few) / (len(few) + len(more))
            for w, (q, i_) in enumerate(((T, range(len(Xte))), (R, ref), (R, seen))):
                c = [q.cells[i] for i in i_]
                c1, c2 = (np.zeros((len(c), R.C + 1), np.float32) if w == 0 and r in (0, a.rounds) else None for _ in range(2))
                v = score(net, q, c, None, text, few, dev, c1)
                both.append((v, v * share + score(net, q, c, None, text, more, dev, c2) * (1 - share) if more else v))
                if c1 is not None:
                    col = c1 * share + c2 * (1 - share)
            (e, f, h), (em, fm, _) = ([x[j] for x in both] for j in (1, 0))
            if r == 0:
                cache.parent.mkdir(exist_ok=True)
                t_ = cache.with_name(f"tmp_{a.name}.npz")
                np.savez(t_, e=e, f=f, h=h, em=em, fm=fm, col=col)
                os.replace(t_, cache)
        if col is not None:
            S[f"col{'_last' if r else '0'}"] = col
        clock["chấm"] += time.time() - t1
        S.update({f"te{r}": e, f"ref{r}": f, f"seen{r}": h, f"few_te{r}": em, f"few_ref{r}": fm})
        u = e / spread(f) + at(dte, 5) / spread(at(loo[ref], 5))
        d = dict(round=r, held=float(np.median(f)), learned=float(np.median(h)), normal=float(np.median(e[yte == 0])), anomaly=float(np.median(e[yte == 1])),
                 width=float(spread(f)), auc_nll=auc(yte, e), auc_mem=auc(yte, at(dte, 5)), auc_sum=auc(yte, u))
        hist.append(d)
        rec(kind="grade", **d)
        say(f"vòng {r}: AUC model {d['auc_nll']:.1f} | trí nhớ {d['auc_mem']:.1f} | cộng {d['auc_sum']:.1f}  ||  NLL hàng đã học {d['learned']:.1f}, giữ riêng {d['held']:.1f}, test thường {d['normal']:.1f}, test bất thường {d['anomaly']:.1f}")
        if d["normal"] - d["learned"] > 3 * max(d["width"], 1e-9) and r:
            say("  CẢNH BÁO: hàng test thường lạ hơn hẳn hàng đã học, có thể đang học thuộc")
        if r and d["normal"] > 3 * hist[0]["normal"]:
            say("  CẢNH BÁO: NLL hàng thường tăng hơn 3 lần so với SFT, model đang hỏng")

    grade(0)
    for r in range(1, a.rounds + 1):
        if a.lam > 0:
            t1, N, H = time.time(), a.n_fake, min(600, a.n_fake)
            o_learn = np.concatenate([rng.permutation(learn) for _ in range(N // len(learn) + 1)])[:N]
            o_held = np.concatenate([rng.permutation(held) for _ in range(H // len(held) + 1)])[:H]
            origin = np.r_[o_learn, o_held]  # hàng giả từ hàng giữ riêng chỉ để đo, không dùng để đẩy
            order = [rng.permutation(R.C) for _ in origin]
            torch.manual_seed(a.seed + r)
            fake, sf, sr, cut = write(net, R, origin, order, n_new, longest, text, a.tail, tok, dev, rng)
            Xf = pd.DataFrame([[tok.decode(c).strip() for c in f] for f in fake], columns=cols)
            far, far0 = rank(at(dist(Xf, origin), 5)), rank(at(loo[origin], 5))
            changed = np.array([any(list(fake[i][c]) != list(R.cells[origin[i]][c]) for c in sf[i]) for i in range(len(origin))])
            q, f = nll_all(net, R, [R.cells[i] for i in origin], order, sr, dev), nll_all(net, R, fake, order, sf, dev)
            line_q = np.sort(q[N:])
            goal = np.where((far > far0) & changed, line_q[(far.clip(0, .98) * (len(line_q) - 1)).astype(int).clip(0, len(line_q) - 1)], -np.inf)
            blind = goal > f
            pool = np.flatnonzero(blind[:N])
            S.update({f"fake{r}_far": far, f"fake{r}_far0": far0, f"fake{r}_nll": f, f"fake{r}_goal": np.where(np.isfinite(goal), goal, np.nan), f"fake{r}_real_nll": q})
            clock["viết"] += time.time() - t1
            valid = [Xf.iloc[i, c] in known[c] for i in range(len(origin)) for c in sf[i] if c not in num and c not in text]
            d = dict(round=r, blind=float(blind.mean()), farther=float(((far > far0) & changed).mean()), changed=float(changed.mean()), cut=float(cut), far=float(far.mean()), far0=float(far0.mean()),
                     valid=float(np.mean(valid)) if valid else None, need=float((goal - f)[blind].mean()) if blind.any() else 0.0,
                     tell_model=auc(np.repeat([0, 1], H), np.r_[q[N:], f[N:]]), tell_memory=auc(np.repeat([0, 1], H), np.r_[far0[N:], far[N:]]))
            rec(kind="fakes", **d)
            say(f"vòng {r}, hàng giả: có đổi {100 * d['changed']:.0f}%, xa hơn hàng gốc {100 * d['farther']:.0f}%, ĐIỂM MÙ {100 * d['blind']:.1f}% (thiếu TB {d['need']:.2f} nat/token), ô không dừng {100 * d['cut']:.1f}%"
                + ("" if d["valid"] is None else f", nhãn hợp lệ {100 * d['valid']:.0f}%") + f" | phân biệt thật/giả trên hàng giữ riêng: model {d['tell_model']:.1f}, trí nhớ {d['tell_memory']:.1f}")
            if d["blind"] < .05:
                say("  CẢNH BÁO: dưới 5% hàng giả là điểm mù, self-play gần như không có lực")
            if d["cut"] > .3 or (d["valid"] is not None and d["valid"] < .5):
                say("  CẢNH BÁO: nhiều hàng giả hỏng định dạng")
            for i in [*pool[:5], *np.flatnonzero(~blind[:N])[:3]]:
                x = dict(blind=bool(blind[i]), far=round(float(far[i]), 2), far0=round(float(far0[i]), 2), nll=round(float(f[i]), 2), goal=None if not np.isfinite(goal[i]) else round(float(goal[i]), 2),
                         cells={cols[c]: [tok.decode(R.cells[origin[i]][c][s:e])[:160], tok.decode(fake[i][c][s:e])[:160]] for c, (s, e) in sf[i].items()})
                rec(kind="example", round=r, **x)
                if r == 1:
                    say(f"  ví dụ {'ĐIỂM MÙ' if x['blind'] else 'bỏ qua '} xa {x['far0']} -> {x['far']}, NLL {x['nll']} / đích {x['goal']}: " + "; ".join(f"{k[:25]}: {v[0][:40]!r} -> {v[1][:40]!r}" for k, v in list(x["cells"].items())[:4]))
        else:
            pool, goal = np.array([], int), None
        # ---------- train một vòng; optimizer mới mỗi vòng như DiSPaT
        t1 = time.time()
        net.train()
        par = list(net.parameters())
        opt, skipped = torch.optim.AdamW(par, lr=a.lr), 0
        g1, g2 = np.random.default_rng(1000 * a.seed + r), np.random.default_rng(2000 * a.seed + r)  # mọi lam gặp đúng cùng các hàng thật
        bag, L, G, P = np.array([], int), [], [], []
        for s in range(a.steps):
            while len(bag) < a.batch_size:
                bag = np.r_[bag, g1.permutation(learn)]
            i, bag = bag[:a.batch_size], bag[a.batch_size:]
            v, _, _ = token_nll(net, R.batch([(R.cells[j], g1.permutation(R.C), None) for j in i], dev))
            loss = v.mean()
            L.append(loss.detach())
            if len(pool):
                j = g2.choice(pool, a.batch_size)
                gap = (torch.as_tensor(goal[j], device=dev, dtype=torch.float32) - row_nll(net, R, [(fake[q_], order[q_]) for q_ in j], [sf[q_] for q_ in j], dev)).clamp(min=0)
                loss = loss + a.lam * gap.mean()
                G.append(gap.detach().mean())
                P.append((gap.detach() > 0).float().mean())
            opt.zero_grad(set_to_none=True)
            if torch.isfinite(loss):
                loss.backward()
                torch.nn.utils.clip_grad_norm_(par, 0.7)
                opt.step()
            else:
                skipped += 1
        if skipped > 0.01 * a.steps:
            raise SystemExit(f"vòng {r}: {skipped}/{a.steps} bước có loss không hữu hạn")
        q10 = lambda v: [float(x) for x in torch.stack(v).float().cpu().numpy().reshape(-1)[:len(v) // 10 * 10].reshape(10, -1).mean(1)] if len(v) >= 10 else []  # noqa: E731
        l, k, b = q10(L), q10(G), q10(P)
        rec(kind="train", round=r, nll=l, gap=k, pushing=b)
        say(f"vòng {r}, train {a.steps} bước ({a.steps * a.batch_size / len(learn):.1f} lượt mỗi hàng): NLL/token {l[0]:.3f} -> {l[-1]:.3f}" + (f"; lực đẩy (thiếu/token) {k[0]:.3f} -> {k[-1]:.3f}, hàng còn bị đẩy {100 * b[0]:.0f}% -> {100 * b[-1]:.0f}%" if k else "; không có lực đẩy") if l else f"vòng {r}: train xong")
        del opt
        clock["train"] += time.time() - t1
        grade(r)

    S["test_far"] = rank(at(dte, 5))
    np.savez_compressed(out / f"{a.name}.npz", y=yte.astype(np.int8), columns=np.array(cols + ["<khung câu>"]), dte=np.stack([at(dte, k) for k in KS], 1).astype(np.float32), dref=np.stack([at(loo[ref], k) for k in KS], 1).astype(np.float32), **{k: v.astype(np.float16 if k.startswith(("col", "fake")) else np.float32) for k, v in S.items()})
    tmp = out / f"{a.name}.tmp"
    tmp.write_text(json.dumps(dict(name=a.name, dataset=a.dataset, args=vars(a), n_train=n, held=int(n_held), n_test=len(Xte), anomalies=int(yte.sum()), rounds=hist, clock={k: v / 60 for k, v in clock.items()}, minutes=(time.time() - t0) / 60,
                                   peak_gb=torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0), ensure_ascii=False, indent=1))
    os.replace(tmp, out / f"{a.name}.json")
    say(f"XONG, {(time.time() - t0) / 60:.0f} phút ({', '.join(f'{k} {v / 60:.0f}' for k, v in clock.items())}), bộ nhớ đỉnh {torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0:.0f} GB")


if __name__ == "__main__":
    main()
