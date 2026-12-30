"""OT self-play, bước đo lỗi: OT cho biết hàng giả nào sai, sai nhiều hay ít. Kết quả là trọng số w (trung bình 1) cho từng cặp thật/giả.

1. Mỗi ô được sinh lại (cột chữ dài: 20% cuối của văn bản) được biểu diễn bằng trạng thái ẩn lớp cuối của đối thủ, trung bình trên các token của ô.
2. Trong từng cột, Sinkhorn ghép các ô giả với các ô thật cùng cột. Chi phí vận chuyển của một ô = độ khó ghép với dữ liệu thật.
   Hàng được chia hai nửa và ghép chéo: ô của hàng i không bao giờ được ghép với chính hàng gốc i, nếu không ô giả sẽ trông rẻ một cách giả tạo.
3. u = tỉ lệ ô THẬT có chi phí thấp hơn ô giả; mức sai = max(0, 2u - 1): giống thật thì 0. Trọng số của hàng = trung bình các ô của nó, rồi chia cho trung bình chung.
Không có tham số riêng theo bộ dữ liệu. --flat: mọi trọng số bằng 1, để biết OT có giá trị riêng hay chỉ là nhờ đổi cách đẩy.
"""
import argparse
import json
import math
import pickle
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

MAX_LEN = 2048


def sinkhorn_cost(X, Y, eps=0.05, it=200):
    """Chi phí vận chuyển trung bình của từng hàng của X tới tập Y (khoảng cách cosine)."""
    c = 1 - X @ Y.T
    f, g = X.new_zeros(len(X)), X.new_zeros(len(Y))
    la, lb = -math.log(len(X)), -math.log(len(Y))
    for _ in range(it):
        f = -eps * torch.logsumexp((g - c) / eps + lb, 1)
        g = -eps * torch.logsumexp((f[:, None] - c) / eps + la, 0)
    p = ((f[:, None] + g - c) / eps + la + lb).exp()
    return (p * c).sum(1) / p.sum(1)


def cell_error(real, fake, seed=0):
    """real[i], fake[i]: biểu diễn ô thật và ô giả của cùng một hàng, trong cùng một cột. Trả về (mức sai 0..1, chi phí thật, chi phí giả)."""
    n = len(real)
    real, fake = real.double(), fake.double()
    if n < 4:
        nan = torch.full((n,), float("nan"))
        return torch.zeros(n), nan, nan
    mu, sd = real.mean(0), real.std(0) + 1e-6
    real, fake = F.normalize((real - mu) / sd, dim=1), F.normalize((fake - mu) / sd, dim=1)
    q = torch.randperm(n, generator=torch.Generator().manual_seed(seed)).to(real.device)
    a, b = q[:n // 2], q[n // 2:]
    cr, cf, w = real.new_zeros(n), real.new_zeros(n), real.new_zeros(n)
    for i, j in ((a, b), (b, a)):
        cr[i], cf[i] = sinkhorn_cost(real[i], real[j]), sinkhorn_cost(fake[i], real[j])
        srt = cr[i].sort()[0]
        u = (torch.searchsorted(srt, cf[i]) + torch.searchsorted(srt, cf[i], right=True)).double() / (2 * len(i))  # hoà thì tính một nửa
        w[i] = (2 * u - 1).clamp(min=0)
    return w.cpu(), cr.cpu(), cf.cpu()


def squeeze(v):
    return re.sub(r"\s+", " ", str(v)).strip()


def clean(v):
    """Cùng cách script gốc làm sạch giá trị sinh ra, áp cho cả ô thật để OT so nội dung chứ không so định dạng."""
    return re.sub(r"\s+", " ", str(v).strip().strip("\"'()[]{}")).strip()


def cells(pair, tok):
    """[(văn bản cả hàng, [(cột, đầu, cuối) theo ký tự])] cho hàng thật rồi hàng giả; các ô sinh lại đứng cuối."""
    target, res = pair["target_features"], []
    if len(pair["features_order"]) == 1:  # chỉ có một cột chữ: 80% đầu là ngữ cảnh, như script gốc
        c = target[0]
        text = str(pair["chosen_row"][c]).strip()
        ids = tok.encode(text, add_special_tokens=False)
        k = int(len(ids) * 0.8)
        head, tail = tok.decode(ids[:k]).strip(), squeeze(tok.decode(ids[k:]))
        for v in (tail, squeeze(pair["generated_values"].get(c, "")) or tail):
            s = f" {c} is {head} "
            res.append((s + v + " ", [(c, len(s), len(s) + len(v))]))
        return res
    context = [f for f in pair["features_order"] if f not in target]
    for row in ("chosen_row", "rejected_row"):
        s = ",".join(f" {f} is {str(pair['chosen_row'][f]).strip()} " for f in context)
        spans = []
        for f in target:
            v = clean(pair[row][f])
            s += ("," if s else "") + f" {f} is "
            spans.append((f, len(s), len(s) + len(v)))
            s += v + " "
        res.append((s, spans))
    return res


@torch.no_grad()
def represent(net, tok, items, budget=60000):
    """Trung bình trạng thái ẩn lớp cuối trên từng ô. items: [(văn bản, spans)] -> danh sách tensor [số ô, d]."""
    dev, enc = next(net.parameters()).device, []
    for text, spans in items:
        e = tok(text, return_offsets_mapping=True, add_special_tokens=False)
        cut = max(0, len(e["input_ids"]) - MAX_LEN)  # ô sinh lại nằm cuối nên cắt bớt phần đầu
        off = e["offset_mapping"][cut:]
        pos = []
        for _, a, b in spans:
            p = [t for t, (x, y) in enumerate(off) if y > max(a - 1, 0) and x < max(b, a)] or [len(off) - 1]
            pos.append((p[0], p[-1] + 1))
        enc.append((e["input_ids"][cut:], pos))
    out, order, i = [None] * len(enc), sorted(range(len(enc)), key=lambda j: -len(enc[j][0])), 0
    while i < len(order):
        part = order[i:i + max(1, min(256, budget // len(enc[order[i]][0])))]
        i += len(part)
        T = len(enc[part[0]][0])
        ids, att = torch.zeros(len(part), T, dtype=torch.long), torch.zeros(len(part), T, dtype=torch.long)
        for r, j in enumerate(part):
            n = len(enc[j][0])
            ids[r, :n], att[r, :n] = torch.tensor(enc[j][0]), 1
        h = net.model(input_ids=ids.to(dev), attention_mask=att.to(dev)).last_hidden_state.float()
        for r, j in enumerate(part):
            out[j] = torch.stack([h[r, a:b].mean(0) for a, b in enc[j][1]]).cpu()
    return out


def weigh(pairs, net, tok, dev):
    items = [cells(p, tok) for p in pairs]
    rep = represent(net, tok, [x[0] for x in items] + [x[1] for x in items])
    n, by_col = len(pairs), defaultdict(list)
    for i, x in enumerate(items):
        for j, (c, _, _) in enumerate(x[0][1]):
            by_col[c].append((i, j))
    err, stat = [[] for _ in pairs], {}
    for c, at in by_col.items():
        real, fake = (torch.stack([rep[i + s][j] for i, j in at]).to(dev) for s in (0, n))
        e, cr, cf = cell_error(real, fake)
        for (i, _), v in zip(at, e.tolist()):
            err[i].append(v)
        ok = len(at) >= 4
        stat[str(c)] = dict(n=len(at), cost_real=float(cr.median()), cost_fake=float(cf.median()), error=float(e.mean()),
                            auc_fake_vs_real=100 * float((cf[:, None] > cr[None]).double().mean() + 0.5 * (cf[:, None] == cr[None]).double().mean()) if ok else None)
    w = np.array([np.mean(v) for v in err])
    return w / max(w.mean(), 1e-6) if w.max() > 0 else np.ones(n), stat


def main():
    import common as C
    p = argparse.ArgumentParser()
    p.add_argument("--opponent", required=True, help="model vòng trước, đã sinh ra hàng giả vòng này")
    p.add_argument("--gen_dir", required=True)
    p.add_argument("--iteration", type=int, required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--diag", required=True)
    p.add_argument("--flat", action="store_true")
    a = p.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dev, k = C.device(), a.iteration
    net = tok = None
    if not a.flat:
        tok = AutoTokenizer.from_pretrained(a.opponent)
        net = AutoModelForCausalLM.from_pretrained(a.opponent, torch_dtype=torch.bfloat16).to(dev).eval()
    ws, info = [], []
    for i in [0] if k == 0 else [k - 1, k]:  # đúng thứ tự script self-play gốc ghép các vòng
        with open(Path(a.gen_dir) / f"iter{i}" / f"spin_dataset_iter{i}.pkl", "rb") as f:
            pairs = pickle.load(f)
        w, stat = (np.ones(len(pairs)), {}) if a.flat else weigh(pairs, net, tok, dev)
        assert np.isfinite(w).all() and (w >= 0).all()
        ws.append(w)
        same = np.array([all(str(q["chosen_row"][c]) == str(q["rejected_row"][c]) for c in q["target_features"]) for q in pairs])

        def show(j):
            q = pairs[j]
            return dict(w=round(float(w[j]), 3), cells={str(c): [str(q["chosen_row"][c])[-200:], str(q["rejected_row"][c])[-200:]] for c in q["target_features"]})
        o = np.argsort(-w, kind="stable")
        info.append(dict(iteration=k, generated_at=i, pairs=len(w), zero_weight=float((w == 0).mean()), max_weight=float(w.max()), identical=float(same.mean()),
                         weight_identical=float(w[same].mean()) if same.any() else None, columns=stat, most_wrong=[show(j) for j in o[:15]], least_wrong=[show(j) for j in o[-15:]]))
    np.save(a.out, np.concatenate(ws).astype(np.float32))
    Path(a.diag).parent.mkdir(parents=True, exist_ok=True)
    Path(a.diag).write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    print("trọng số OT:", [(x["generated_at"], x["pairs"], round(x["zero_weight"], 3)) for x in info])


if __name__ == "__main__":
    main()
