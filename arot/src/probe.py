"""Phân tích cần GPU, chạy sau khi mọi phương pháp của một (bộ dữ liệu, seed) đã xong.

1. Hướng cập nhật trọng số: các phương pháp có đi cùng hướng với SFT không, đổi bao nhiêu.
2. Hàng giả của DiSPaT: có hợp lệ không, có trùng hàng thật không, từng model có phân biệt được không.
3. Vết từng token trên cùng một nhóm hàng test cố định.
"""
import argparse
import json
import pickle
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from safetensors import safe_open

import common as C

p = argparse.ArgumentParser()
p.add_argument("--dataset", required=True)
p.add_argument("--data_dir", required=True)
p.add_argument("--base", required=True)
p.add_argument("--ckpt", nargs="*", default=[], help="tên=đường dẫn, theo thứ tự")
p.add_argument("--fakes", default="")
p.add_argument("--out", required=True)
p.add_argument("--trace", type=int, default=0)
p.add_argument("--batch_size", type=int, default=32)
p.add_argument("--model", default="smol-360")
a = p.parse_args()
out, dev = Path(a.out), C.device()
out.mkdir(parents=True, exist_ok=True)
paths = dict(c.split("=", 1) for c in a.ckpt)
Xtr, Xte, _, yte = C.load_split(a.dataset, a.data_dir)


def geometry():
    names = list(paths)
    base = safe_open(str(Path(a.base) / "model.safetensors"), "pt")
    files = [safe_open(str(Path(paths[n]) / "model.safetensors"), "pt") for n in names]
    gram, norm0, changed, total, groups = np.zeros((len(names),) * 2), 0.0, np.zeros(len(names)), 0, {}
    for key in base.keys():
        w0 = base.get_tensor(key).to(dev)
        d = torch.stack([(f.get_tensor(key).to(dev).float() - w0.float()).flatten() for f in files])
        g = (d @ d.T).double().cpu().numpy()
        gram += g
        n0 = w0.float().pow(2).sum().item()
        norm0 += n0
        changed += (d != 0).sum(1).cpu().numpy()
        total += w0.numel()
        lay = re.search(r"layers\.(\d+)\.", key)
        k = f"layer_{int(lay.group(1)):02d}" if lay else key.replace("model.", "")
        e = groups.setdefault(k, [np.zeros(len(names)), 0.0])
        e[0] += np.diag(g)
        e[1] += n0
    s = np.sqrt(np.diag(gram)).clip(1e-12)
    (out / "geometry.json").write_text(json.dumps(dict(
        names=names, rel_norm=(s / norm0 ** 0.5).tolist(), changed=(changed / total).tolist(), cos=(gram / np.outer(s, s)).tolist(),
        layers={k: (np.sqrt(v[0]) / max(v[1], 1e-12) ** 0.5).tolist() for k, v in groups.items()}), indent=1))


def text(v):
    return "None" if v is None or (isinstance(v, float) and np.isnan(v)) else str(v).strip()


def fakes():
    cols, res, info = list(Xtr.columns), {}, []
    seen = {c: {text(v) for v in Xtr[c]} for c in cols}
    for f in sorted(Path(a.fakes).glob("iter*/spin_dataset_iter*.pkl")):
        k = int(re.search(r"iter(\d+)\.pkl", f.name).group(1))
        with open(f, "rb") as h:
            pairs = pickle.load(h)
        st = {}
        for q in pairs:
            for c in q["target_features"]:
                r, g = text(q["chosen_row"][c]), text(q["rejected_row"][c])
                e = st.setdefault(str(c), [0, 0, 0])
                e[0] += 1
                e[1] += r == g
                e[2] += g in seen[c]
        same = np.mean([all(text(q["chosen_row"][c]) == text(q["rejected_row"][c]) for c in cols) for q in pairs])
        info.append(dict(iteration=k, pairs=len(pairs), identical_rows=float(same),
                         columns={c: dict(n=n, same_as_real=s / n, value_seen_in_train=t / n) for c, (n, s, t) in st.items()}))
        pick = np.random.default_rng(0).permutation(len(pairs))[:500]
        for w in ("chosen", "rejected"):
            res[k, w] = pd.DataFrame([[text(pairs[i][w + "_row"][c]) for c in cols] for i in pick], columns=cols)
        with open(out / f"fakes_iter{k}.jsonl", "w", encoding="utf-8") as h:
            for i in pick[:100]:
                q = pairs[i]
                h.write(json.dumps({str(c): [text(q["chosen_row"][c])[-400:], text(q["rejected_row"][c])[-400:]] for c in q["target_features"]}, ensure_ascii=False) + "\n")
    (out / "fakes_stats.json").write_text(json.dumps(info, indent=1, ensure_ascii=False))
    return res


if paths:
    geometry()
pairs = fakes() if a.fakes and Path(a.fakes).exists() else {}
emb = C.load_cost_embedding(a.model, dev)
rng = np.random.default_rng(0)
rows = np.concatenate([np.sort(rng.permutation(np.where(yte == c)[0])[:12]) for c in (0, 1)])
save = {}
for name in ["sft", *paths]:
    m = C.load_anollm(a.base if name == "sft" else paths[name], a.dataset)
    for (k, w), df in pairs.items():
        s = C.score(m, df, emb, 3, a.batch_size)
        for q in C.KINDS:
            save[f"{name}|{k}|{w}|{q}"] = s[q].mean(1).astype(np.float32)
    if a.trace:
        C.write_trace(m, Xte, yte, rows, emb, out / f"trace_{name}.jsonl.gz")
    del m
    torch.cuda.empty_cache()
if save:
    np.savez_compressed(out / "fakes_scores.npz", **save)
(out / "DONE").write_text("ok")
print("probe xong", a.dataset, list(paths))
