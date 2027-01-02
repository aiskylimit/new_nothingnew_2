"""Self-play lệch thông tin: viết đóng sách, chấm mở sách. Một (bộ dữ liệu, model xuất phát) mỗi lần chạy.

Đóng sách  = model xuất phát (SFT, hoặc DiSPaT vòng cuối), giữ nguyên: viết lại vài ô của hàng thật, đúng token như lúc SFT và lúc chấm. Điểm của nó cũng được giữ nguyên khi cộng điểm.
Mở sách    = bản sao của model đó, được đọc thêm k hàng train gần nhất (không có chính hàng gốc) trước khi đọc hàng cần chấm.

  open      giai đoạn 1: mở sách, chỉ học hàng thật
  open_sp   giai đoạn 2 = phương pháp: open + S2 bước, thêm lực đẩy hàng giả có điểm dừng:
            thiếu = max(0, Q(xa(giả)) - NLL các ô viết lại), chỉ khi hàng giả xa hàng thật hơn hàng gốc và có ô khác
            xa = tỉ lệ hàng train có khoảng cách hàng xóm nhỏ hơn; Q(u) = phân vị u của chính NLL đó trên hàng thật

  Đối chứng, chỉ chạy khi thêm vào --arms:
  closed    train thêm cùng số bước với open nhưng không có hàng xóm
  open_more open + S2 bước, không đẩy

Điểm cuối, chốt trước, giống nhau cho mọi bộ: đóng sách/s + 5NN/s + open_sp/s, s = độ rộng trên 500 hàng train đầu. Nhãn test chỉ dùng để tính AUC lúc in ra.
"""
import argparse
import copy
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

import common as C
from knn import Neighbours, spread


class Rows:
    """Ghép token đúng như AnoLLMDataset._getitem: tên cột, 'is ', giá trị, dấu phẩy; cột cuối kết thúc bằng eos. SmolLM không có bos ở đầu hàng."""

    def __init__(self, m, df):
        ds = C.make_dataset(m, df)
        self.names, self.cells = ds.tokenized_feature_names, ds.processed_data
        tok = m.tokenizer
        self.comma, self.eos, self.C = tok.convert_tokens_to_ids(","), tok.convert_tokens_to_ids(tok.eos_token), len(self.names)
        assert not tok.bos_token_id, "định dạng có bos: phải sửa chỗ ghép token"

    def one(self, cells, order):
        ids, col = [], []  # col[i]: token i thuộc cột nào; C = khung câu. Token cuối của ô (dấu phẩy, eos) tính vào ô như code gốc
        for n, c in enumerate(order):
            ids += self.names[c] + list(cells[c]) + [self.eos if n == self.C - 1 else self.comma]
            col += [self.C] * len(self.names[c]) + [int(c)] * (len(cells[c]) + 1)
        return ids, col

    def batch(self, items, dev, max_len=8192):
        """items: (ô của hàng, thứ tự cột, các hàng xóm hoặc None). Hàng xóm cùng thứ tự cột, gần nhất đứng sát hàng cần chấm."""
        seqs = []
        for cells, order, near in items:
            ids, col = self.one(cells, order)
            col[0] = -1  # token đầu hàng không được chấm, để đóng sách và mở sách tính trên đúng cùng các token
            for q in near or []:
                a = self.one(q, order)[0]
                if len(a) + len(ids) > max_len:
                    break
                ids, col = a + ids, [-1] * len(a) + col
            seqs.append((ids, col))
        L = max(len(a) for a, _ in seqs)
        ids, col, att = torch.full((len(seqs), L), self.eos), torch.full((len(seqs), L), -1), torch.zeros(len(seqs), L, dtype=torch.long)
        for i, (a, c) in enumerate(seqs):
            ids[i, :len(a)], col[i, :len(a)], att[i, :len(a)] = torch.tensor(a), torch.tensor(c), 1
        return ids.to(dev), att.to(dev), col[:, 1:].to(dev)


def token_nll(net, batch):
    """NLL của từng token được chấm, hàng và cột của nó. Chỉ tính logit ở các chỗ đó."""
    ids, _, col = batch  # đệm nằm bên phải và model chỉ nhìn về trước, nên không cần mặt nạ: kết quả như nhau, nhanh hơn nhiều
    at = (col >= 0).nonzero(as_tuple=True)
    with torch.autocast(ids.device.type, torch.bfloat16):
        h = net.model(input_ids=ids, use_cache=False).last_hidden_state
        g = net.lm_head(h[at[0], at[1]])
    return F.cross_entropy(g.float(), ids[at[0], at[1] + 1], reduction="none"), at[0], col[at]


TOKENS = int(os.environ.get("OPEN_TOKENS", "200000"))  # cỡ nhóm khi chấm điểm, cho B200; thử trên máy nhỏ thì đặt 3000. Chỉ đổi tốc độ


def groups(R, idx, cells, near, total=TOKENS, scored=TOKENS * 4 // 25):
    """Chia hàng thành các nhóm vừa đủ lớn cho GPU: cả nhóm tối đa `total` token kể cả đệm, trong đó `scored` token được chấm."""
    frame, out, cur, big, small = sum(map(len, R.names)) + R.C, [], [], 0, 0
    size = lambda c: frame + sum(map(len, c))  # noqa: E731
    for i in idx:
        a = size(cells[i])
        b = min(8192, a + sum(map(size, near[i]))) if near else a
        if cur and (max(big, b) * (len(cur) + 1) > total or max(small, a) * (len(cur) + 1) > scored):
            out.append(cur)
            cur, big, small = [], 0, 0
        cur.append(i)
        big, small = max(big, b), max(small, a)
    return out + [cur] if cur else out


@torch.no_grad()
def score(net, R, cells, near, text, perms, dev, by_col=None):
    """Điểm NLL mỗi hàng, cùng quy ước với code gốc: cộng mọi token; bộ có cột chữ thì cột chữ lấy trung bình và bỏ khung câu."""
    net.eval()
    out = np.zeros(len(cells))
    parts = groups(R, np.argsort([-sum(map(len, c)) for c in cells], kind="stable").tolist(), cells, near)
    for p in perms:
        for i in parts:
            v, r, c = token_nll(net, R.batch([(cells[j], p, near and near[j]) for j in i], dev))
            s, n = (torch.zeros(len(i), R.C + 1, device=dev).index_put_((r, c), q, accumulate=True) for q in (v, torch.ones_like(v)))
            if text:
                s[:, text] /= n[:, text].clamp(min=1)
                s = s[:, :R.C]
            out[i] += s.sum(1).double().cpu().numpy() / len(perms)
            if by_col is not None:  # [số hàng, số cột + khung câu]
                by_col[i, :s.shape[1]] += s.float().cpu().numpy() / len(perms)
    return out


def part_nll(net, R, items, target, dev):
    """Tổng NLL trên các ô được viết lại. target[i]: các cột đó."""
    v, r, c = token_nll(net, R.batch(items, dev))
    on = torch.zeros(len(items), R.C + 1, device=dev)
    for i, t in enumerate(target):
        on[i, torch.as_tensor(np.asarray(t), device=dev)] = 1
    return torch.zeros(len(items), device=dev).index_add_(0, r, v * on[r, c])


@torch.no_grad()
def write(net, R, cells, origin, order, n_new, longest, tok, dev, bs):
    """Model đóng sách viết lại n_new cột cuối theo thứ tự của từng hàng, ô sau thấy ô trước vừa viết."""
    net.eval()
    fake, cut, pad = [list(cells[i]) for i in origin], 0, tok.eos_token_id
    for t in range(R.C - n_new, R.C):
        for a in range(0, len(fake), bs):
            idx, seqs = range(a, min(a + bs, len(fake))), []
            for i in idx:
                s = []
                for c in order[i][:t]:
                    s += R.names[c] + list(fake[i][c]) + [R.comma]
                seqs.append(s + R.names[order[i][t]])
            L = max(map(len, seqs))
            ids = torch.tensor([[pad] * (L - len(s)) + s for s in seqs], device=dev)
            att = torch.tensor([[0] * (L - len(s)) + [1] * len(s) for s in seqs], device=dev)
            top = max(longest[order[i][t]] for i in idx) + 2
            with torch.autocast(dev.type, torch.bfloat16):
                g = net.generate(input_ids=ids, attention_mask=att, do_sample=True, temperature=1.0, top_k=0, top_p=1.0, max_new_tokens=top,
                                 eos_token_id=[R.comma, R.eos], pad_token_id=pad)[:, L:].tolist()
            for i, s in zip(idx, g):
                end = next((n for n, x in enumerate(s) if x in (R.comma, R.eos)), None)
                c = order[i][t]
                cut += end is None
                fake[i][c] = s[:end][:longest[c]]
    return fake, cut / (len(fake) * n_new)


def auc(y, s):
    from sklearn.metrics import roc_auc_score
    return round(100 * float(roc_auc_score(y, s)), 2)


def main():
    p = argparse.ArgumentParser()
    for q in ("init", "closed_scores", "dataset", "data_dir", "out", "name"):
        p.add_argument("--" + q, required=True)
    for q, t, v in (("steps", int, 2000), ("steps2", int, 1000), ("batch_size", int, 8), ("lr", float, 5e-5), ("lam", float, 1.0), ("k", int, 5), ("n_new", int, 5),
                    ("n_fake", int, 3000), ("n_perm", int, 21), ("seed", int, 42)):
        p.add_argument("--" + q, type=t, default=v)
    p.add_argument("--arms", default="open_sp", help="thêm closed,open_more khi cần đối chứng")
    p.add_argument("--save", default="", help="thư mục lưu model giám khảo")
    a = p.parse_args()
    arms = a.arms.split(",")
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

    m = C.load_anollm(a.init, a.dataset)
    tok, textual = m.tokenizer, list(m.textual_columns)
    m.model = None
    closed0 = AutoModelForCausalLM.from_pretrained(a.init, torch_dtype=torch.float32).to(dev).eval()
    Xtr, Xte, _, yte = C.load_split(a.dataset, a.data_dir)
    z = np.load(a.closed_scores)
    assert np.array_equal(z["y"], yte), "điểm đóng sách không cùng thứ tự hàng test"
    cols = list(Xtr.columns)
    text = [cols.index(c) for c in textual]
    R, T = Rows(m, Xtr), Rows(m, Xte)
    near = Neighbours(Xtr, textual, dev, a.k)
    book = lambda who: [[R.cells[j] for j in q] for q in who]  # noqa: E731
    loo, who_tr = near.nearest(Xtr, np.arange(len(Xtr)))
    dte, who_te = near.nearest(Xte)
    ntr, nte = book(who_tr), book(who_te)

    # ---------- đóng sách viết hàng giả
    N, n_new = a.n_fake, min(a.n_new, R.C - 1)
    origin = np.concatenate([rng.permutation(len(Xtr)) for _ in range(N // len(Xtr) + 1)])[:N]
    order = [rng.permutation(R.C) for _ in range(N)]
    longest = [max(len(c[j]) for c in R.cells) for j in range(R.C)]
    fake, cut = write(closed0, R, R.cells, origin, order, n_new, longest, tok, dev, max(4, TOKENS // 800))
    target = [o[-n_new:] for o in order]
    changed = np.array([any(list(fake[i][c]) != list(R.cells[origin[i]][c]) for c in target[i]) for i in range(N)])
    Xf = pd.DataFrame([[tok.decode(f[j]).strip() for j in range(R.C)] for f in fake], columns=cols)
    dfk, who_f = near.nearest(Xf, origin)
    kept = np.ones((N, R.C), bool)
    for i, t in enumerate(target):
        kept[i, t] = False
    nk = book(near.nearest(Xf, origin, use=kept)[1])  # hàng xóm chỉ theo các ô giữ nguyên: hàng thật và hàng giả có chung đúng các hàng xóm này (điều kiện của mệnh đề 2)
    nf, far, far0 = book(who_f), near.rank(dfk), near.rank(loo)[origin]
    held_rows = set(rng.permutation(len(Xtr))[:max(1, len(Xtr) // 5)].tolist())
    held = np.array([i in held_rows for i in origin])
    num = [j for j, c in enumerate(cols) if str(Xtr[c].dtype).startswith(("float", "int", "uint"))]
    neg = lambda X: float(np.mean([str(v).strip().startswith("-") for j in num for v in X.iloc[:, j]])) if num else 0.0  # noqa: E731
    known = [set(Xtr.iloc[:, j].astype(str).str.strip()) for j in range(R.C)]
    valid = [Xf.iloc[i, c] in known[c] for i in range(N) for c in target[i] if c not in num and c not in text]
    info = dict(changed=float(changed.mean()), cut=float(cut), far_fake=float(far.mean()), far_real=float(far0.mean()), neg_real=neg(Xtr), neg_fake=neg(Xf), valid_label=float(np.mean(valid)) if valid else None)
    say("hàng giả:", info)
    for i in range(10):
        rec(kind="fake", far=float(far[i]), far0=float(far0[i]), cells={cols[c]: [tok.decode(R.cells[origin[i]][c])[-80:], Xf.iloc[i, c][-80:]] for c in target[i]})

    sep, gap = {}, {}  # gap: NLL hàng giả trừ hàng thật, trung bình trên các ô viết lại

    def both(net, opened, same=False):
        """NLL các ô viết lại: trên hàng thật gốc và trên hàng giả."""
        net.eval()
        r = []
        with torch.no_grad():
            for cells, nb in (([R.cells[i] for i in origin], nk if same else [ntr[i] for i in origin]), (fake, nk if same else nf)):
                v = np.zeros(N)
                for g in groups(R, range(N), cells, nb if opened else None):
                    v[g] = part_nll(net, R, [(cells[i], order[i], nb[i] if opened else None) for i in g], [target[i] for i in g], dev).double().cpu().numpy()
                r.append(v)
        return r

    def tell(name, net, opened, same=False):
        """Phân biệt hàng giả với hàng thật gốc, chỉ trên các hàng gốc không dùng để đẩy. 50 = không phân biệt được."""
        q, f = both(net, opened, same)
        gap[name] = float((f - q)[held].mean())
        r = auc(np.repeat([0, 1], held.sum()), np.r_[q[held], f[held]])
        say(f"{name}: phân biệt hàng giả {r}")
        return r, q, f

    def train(net, steps, opened, tag, goal=None):
        net = copy.deepcopy(net)
        net.config.use_cache = False
        net.train()
        par = list(net.parameters())
        opt, skipped = torch.optim.AdamW(par, lr=a.lr), 0
        pool = np.where(np.isfinite(goal) & ~held)[0] if goal is not None else []
        g = np.random.default_rng(a.seed + 1)  # open_more và open_sp gặp đúng cùng các hàng thật
        gf = np.random.default_rng(a.seed + 2)
        bag = np.array([], int)
        for s in range(steps):
            if len(bag) < a.batch_size:
                bag = np.r_[bag, *[g.permutation(len(Xtr)) for _ in range(a.batch_size // len(Xtr) + 1)]].astype(int)
            i, bag = bag[:a.batch_size], bag[a.batch_size:]
            v, r, _ = token_nll(net, R.batch([(R.cells[j], g.permutation(R.C), ntr[j] if opened else None) for j in i], dev))
            learn, gap = v.mean(), None
            loss = learn
            if len(pool):
                j = gf.choice(pool, a.batch_size)
                n = part_nll(net, R, [(fake[q], order[q], nf[q]) for q in j], [target[q] for q in j], dev)
                gap = (torch.as_tensor(goal[j], device=dev, dtype=torch.float32) - n).clamp(min=0)
                loss = learn + a.lam * gap.mean() / (len(v) / len(i))  # một token giả không bao giờ bị đẩy mạnh hơn một token thật được học
            opt.zero_grad(set_to_none=True)
            if torch.isfinite(loss):
                loss.backward()
                torch.nn.utils.clip_grad_norm_(par, 0.7)
                opt.step()
            else:
                skipped += 1
            if s % max(1, steps // 50) == 0 or s == steps - 1:
                rec(kind="train", arm=tag, step=s, nll=learn.item(), **({} if gap is None else dict(gap=gap.mean().item(), pushing=(gap > 0).float().mean().item())))
        if skipped > 0.01 * steps:
            raise SystemExit(f"{tag}: {skipped}/{steps} bước có loss không hữu hạn")
        say(f"xong train {tag}, NLL mỗi token {learn.item():.3f}")
        return net

    g = np.random.default_rng(C.PERM_SEED)
    perms = [g.permutation(R.C) for _ in range(a.n_perm)]
    keep = slice(0, 500)
    S, res = {}, {}

    def grade(name, net, opened):
        S[name] = (score(net, T, T.cells, nte if opened else None, text, perms, dev), score(net, R, R.cells[keep], ntr[keep] if opened else None, text, perms[:3], dev))
        res[name] = auc(yte, S[name][0])
        say(f"{name}: AUC test {res[name]}")

    sep["start"], _, _ = tell("start", closed0, False)
    if "closed" in arms:
        net = train(closed0, a.steps, False, "closed")
        sep["closed"], _, _ = tell("closed", net, False)
        grade("closed", net, False)
        del net
    base = train(closed0, a.steps, True, "open")
    del closed0
    sep["open"], q, f = tell("open", base, True)
    sep["open_same"], _, _ = tell("open_same", base, True, True)
    grade("open", base, True)
    use = (far > far0) & changed
    real = np.sort(q[~held])
    goal = np.where(use, real[np.floor(far * (len(real) - 1)).astype(int).clip(0, len(real) - 1)], np.nan)
    info["pushable"], info["blind"] = float(use.mean()), float(np.mean(np.nan_to_num(goal, nan=-np.inf) > f))
    say(f"hàng giả xa hơn hàng gốc {100 * info['pushable']:.0f}%, trong đó model chưa thấy đủ lạ (điểm mù) {100 * info['blind']:.0f}% tổng số")
    for name, gl in (("open_more", None), ("open_sp", goal)):
        if name not in arms:
            continue
        net = train(base, a.steps2, True, name, gl)
        sep[name], _, _ = tell(name, net, True)
        grade(name, net, True)
        if name == "open_sp" and a.save:
            net.config.use_cache = True
            net.save_pretrained(a.save)
            tok.save_pretrained(a.save)
        del net

    # ---------- cộng điểm theo công thức đã chốt
    S["start"], S["nn"] = (z["nll"].astype(float), z["train_nll"].astype(float)), (dte, loo[keep])
    u = lambda *ks: auc(yte, sum(S[k][0] / spread(S[k][1]) for k in ks))  # noqa: E731
    res.update({"start": u("start"), "nn": u("nn"), "start+nn": u("start", "nn"), **{f"start+nn+{k}": u("start", "nn", k) for k in ("open", "open_more", "open_sp") if k in S}})
    np.savez_compressed(out / f"{a.name}.npz", y=yte.astype(np.int8), **{f"{k}_{w}": v[i].astype(np.float32) for k, v in S.items() for i, w in enumerate(("test", "train"))})
    tmp = out / f"{a.name}.tmp"
    tmp.write_text(json.dumps(dict(name=a.name, args=vars(a), n_train=len(Xtr), n_test=len(Xte), anomalies=int(yte.sum()), fakes=info, tell_fake=sep, fake_gap=gap, auc=res, minutes=(time.time() - t0) / 60,
                                   peak_gb=torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0), ensure_ascii=False, indent=1))
    os.replace(tmp, out / f"{a.name}.json")
    say("XONG", json.dumps(res))


if __name__ == "__main__":
    main()
