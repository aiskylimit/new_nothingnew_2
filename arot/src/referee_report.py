"""Báo cáo cho referee.py: thử các cách cộng điểm trên điểm đã lưu, so với Hoàng, phân tích từng khâu. python referee_report.py <kết quả> <zip> <log> [điểm DiSPaT r3]

BA con số cho mỗi bộ, khác nhau ở chỗ có nhìn nhãn test khi chọn tham số hay không:
  mặc định   một cấu hình chốt trước, giống nhau cho mọi bộ. Không nhìn nhãn.
  validation chọn cấu hình trên một nửa tập test, chấm trên nửa còn lại, trung bình nhiều lần chia đôi. Số này công bằng.
  trần       cấu hình có AUC test cao nhất. Lạc quan, vì chọn bằng chính tập chấm. Muốn đưa vào bài thì phải ghi rõ là chọn như vậy.
"""
import json
import os
import sys
import zipfile
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from knn import spread

O, Z = Path(sys.argv[1]), Path(sys.argv[2])
DP = Path(sys.argv[4]) if len(sys.argv) > 4 else None
PAPER = {"ecoli": 96.8, "vifd": 64.2, "seismic": 75.7, "lymphography": 100.0, "fakejob": 88.3, "20news": 87.6}  # Bảng 1, DiSPaT SmolLM-360M; 20news là trung bình 6 bộ con
KS, WS = (1, 5, 20), (.5, 1, 2)
FUSE = [("model", None, 0)] + [("trí nhớ", k, None) for k in KS] + [("cộng", k, w) for k in KS for w in WS] + [("Fisher", k, 1) for k in KS]
DEFAULT = ("5e-5", "1", 4, ("cộng", 5, 1))  # lr, lam, vòng, cách cộng
fname = lambda f: {"model": "chỉ model", "trí nhớ": f"chỉ trí nhớ k{f[1]}", "cộng": f"model + {f[2]:g} x trí nhớ k{f[1]}" if f[2] else "", "Fisher": f"Fisher k{f[1]}"}[f[0]]  # noqa: E731
J = {}
for q in sorted(O.glob("*_lr*_lam*.json")):
    j = json.loads(q.read_text())
    J.setdefault(j["dataset"], {})[tuple(q.stem.split("_lr")[1].split("_lam"))] = (j, np.load(q.with_suffix(".npz")))


def auc_rows(M, y):
    """AUC (%) của từng hàng của M."""
    n1 = int(y.sum())
    return 100 * (rankdata(M, axis=1)[:, y == 1].sum(1) - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1))


def fused(z, r, few=""):
    e, f, D, G = z[f"{few}te{r}"].astype(float), z[f"{few}ref{r}"].astype(float), z["dte"].astype(float), z["dref"].astype(float)
    a, out = e / spread(f), []
    p = lambda ref, v: (1 + len(ref) - np.searchsorted(np.sort(ref), v, "left")) / (1 + len(ref))  # noqa: E731
    for kind, k, w in FUSE:
        if kind == "model":
            out.append(a)
            continue
        c = KS.index(k)
        b = D[:, c] / spread(G[:, c])
        out.append(b if kind == "trí nhớ" else a + w * b if kind == "cộng" else -np.log(p(f, e)) - np.log(p(G[:, c], D[:, c])) + 1e-6 * (a + b))
    return out


def table(d):
    """(khoá của từng tổ hợp, ma trận điểm [tổ hợp, hàng test], nhãn). Vòng 0 là SFT, giống nhau ở mọi cấu hình nên chỉ lấy một lần."""
    keys, M, y, first = [], [], None, True
    for (lr, lam), (j, z) in sorted(J[d].items()):
        y = z["y"].astype(int)
        for r in range(0 if first else 1, len(j["rounds"])):
            for f, s in zip(FUSE, fused(z, r)):
                if f[0] != "trí nhớ" or (r == 0 and first):
                    keys.append((lr, lam, r, f) if r else ("-", "-", 0, f))
                    M.append(s)
        first = False
    return keys, np.array(M), y


def half(Ms, ys, n=30):
    """Chọn tổ hợp trên nửa A, chấm trên nửa B. Ms, ys: nhiều bộ con dùng chung một lựa chọn (20news), hoặc một bộ."""
    g, out = np.random.default_rng(0), []
    for _ in range(n):
        A, B = 0, 0
        for M, y in zip(Ms, ys):
            h = np.zeros(len(y), bool)
            for c in (0, 1):
                i = g.permutation(np.flatnonzero(y == c))
                h[i[:len(i) // 2]] = True
            A, B = A + auc_rows(M[:, h], y[h]) / len(ys), B + auc_rows(M[:, ~h], y[~h]) / len(ys)
        out.append(B[int(np.argmax(A))])
    return float(np.mean(out)), float(np.std(out))


def delta(Ms1, Ms0, ys, n=200):
    """AUC(1) - AUC(0) trên cùng các hàng test, và sai số chuẩn của hiệu (bootstrap theo cặp)."""
    g, d = np.random.default_rng(0), np.zeros(n)
    for a, b, y in zip(Ms1, Ms0, ys):
        p, q, M = np.flatnonzero(y == 1), np.flatnonzero(y == 0), np.stack([a, b])
        for t in range(n):
            i = np.r_[g.choice(p, len(p)), g.choice(q, len(q))]
            x = auc_rows(M[:, i], y[i])
            d[t] += (x[0] - x[1]) / len(ys)
    now = np.mean([np.subtract(*auc_rows(np.stack([a, b]), y)) for a, b, y in zip(Ms1, Ms0, ys)])
    return float(now), float(d.std())


def mechanism(d, c, last):
    """Các số đo cơ chế của một bộ ở cấu hình c. Nhãn test chỉ dùng để phân tích."""
    z = J[d][c][1]
    y, sc = z["y"].astype(int), spread(z["ref0"].astype(float))
    up = (z[f"te{last}"].astype(float) - z["te0"]) / sc
    a, b = z[f"te{last}"].astype(float), z["dte"][:, KS.index(5)].astype(float)
    hit = lambda v: (v > np.quantile(v[y == 0], .9))[y == 1]  # noqa: E731
    ha, hb = hit(a), hit(b)
    o = dict(up_an=up[y == 1].mean(), up_no=up[y == 0].mean(), both=(ha & hb).mean(), model=(ha & ~hb).mean(), mem=(hb & ~ha).mean(), none=(~ha & ~hb).mean(),
             corr=np.corrcoef(rankdata(a[y == 0]), rankdata(b[y == 0]))[0, 1], far_an=np.median(z["test_far"][y == 1]), far_no=np.median(z["test_far"][y == 0]), far_bl=np.nan, blind=np.nan)
    if "fake1_far" in z:
        far, bl = (np.concatenate([q(k).astype(float) for k in range(1, last + 1)]) for q in (lambda k: z[f"fake{k}_far"], lambda k: np.nan_to_num(z[f"fake{k}_goal"].astype(float), nan=-np.inf) > z[f"fake{k}_nll"]))
        o.update(blind=bl.mean(), far_bl=np.median(far[bl > 0]) if bl.any() else np.nan)
    return {k: float(v) for k, v in o.items()}


L, detail, warn, tune, mech, colr, hint = [], [], [], [], {}, [], {}
groups_ = [("20news", sorted(d for d in J if d.startswith("20news")))] + [(d, [d]) for d in J if not d.startswith("20news")]
rank_ = list(PAPER)
res = {}
for g, ds in sorted((x for x in groups_ if x[1]), key=lambda x: rank_.index(x[0])):
    T = [table(d) for d in ds]
    keys = [k for k in T[0][0] if all(k in set(t[0]) for t in T)]
    pos = [[t[0].index(k) for k in keys] for t in T]
    Ms, ys = [t[1][p] for t, p in zip(T, pos)], [t[2] for t in T]
    A = np.mean([auc_rows(M, y) for M, y in zip(Ms, ys)], 0)
    at = {k: float(v) for k, v in zip(keys, A)}
    last = max(k[2] for k in keys)
    dk = next((k for k in (DEFAULT[:2] + (last, DEFAULT[3]),) if k in at), None)
    b = int(np.argmax(A))
    v, sd = half(Ms, ys)
    res[g] = dict(hoang=PAPER[g], sft=at[("-", "-", 0, FUSE[0])], mem=at[("-", "-", 0, ("trí nhớ", 5, None))], sftmem=at[("-", "-", 0, ("cộng", 5, 1))], default=at.get(dk), val=v, sd=sd, top=float(A[b]), topk=keys[b], n=len(keys),
                  over=int((A >= PAPER[g] - .05).sum()), sets=len(ds))
    # ---- từng cấu hình
    detail += ["", f"### {g}" + (f" (trung bình {len(ds)} bộ con đã xong)" if len(ds) > 1 or g == "20news" else ""), "", "| lr | lam | model, vòng 0 tới cuối | model + trí nhớ, vòng 0 tới cuối | điểm mù % theo vòng | model phân biệt giả | trí nhớ phân biệt giả |", "|---|---|---|---|---|---|---|"]
    conf = sorted({k[:2] for k in keys if k[2]}, key=lambda x: (float(x[0]), float(x[1])))
    for lr, lam in conf:
        seq = lambda f: " / ".join(f"{at[('-', '-', 0, f) if r == 0 else (lr, lam, r, f)]:.1f}" for r in range(last + 1) if r == 0 or (lr, lam, r, f) in at)  # noqa: E731
        F = [[json.loads(x) for x in (O / f"{d}_lr{lr}_lam{lam}.jsonl").read_text().splitlines()] for d in ds]
        F = [[x for x in q if x["kind"] == "fakes"] for q in F]
        col = lambda k, m=1: " / ".join(f"{m * np.mean([q[i][k] for q in F]):.0f}" for i in range(min(map(len, F)))) or "-"  # noqa: E731
        detail.append(f"| {lr} | {lam} | {seq(FUSE[0])} | {seq(('cộng', 5, 1))} | {col('blind', 100)} | {col('tell_model')} | {col('tell_memory')} |")
    if g == "20news" and dk:
        detail += ["", "| bộ con | SFT | chỉ trí nhớ | mặc định | Hoàng công bố cho bộ con này (khác cách chia) |", "|---|---|---|---|---|"]
        pub = dict(zip([f"20news-{i}" for i in range(6)], (90.3, 91.1, 92.8, 83.9, 94.3, 92.9)))
        detail += [f"| {d} | " + " | ".join(f"{auc_rows(M[keys.index(k)][None], y)[0]:.1f}" for k in (("-", "-", 0, FUSE[0]), ("-", "-", 0, ("trí nhớ", 5, None)), dk)) + f" | {pub[d]} |" for d, M, y in zip(ds, Ms, ys)]
    # ---- self-play có công không: cùng lr, cùng vòng, cùng hàng thật, chỉ khác lam
    gain = [(lr, lam, np.mean([at[(lr, lam, r, f)] - at[(lr, "0", r, f)] for r in range(1, last + 1) for f in (FUSE[0], ("cộng", 5, 1)) if (lr, lam, r, f) in at and (lr, "0", r, f) in at])) for lr, lam in conf if lam != "0" and (lr, "0") in conf]
    res[g]["push"] = float(np.mean([x[2] for x in gain])) if gain else None
    if gain:
        detail += ["", "Đẩy so với không đẩy (cùng lr, trung bình mọi vòng): " + ", ".join(f"lr {a_} lam {b_}: {c_:+.2f}" for a_, b_, c_ in gain)]
    # ---- dò có đáng không: mỗi lần chỉ đổi một thứ so với cấu hình gốc
    if dk:
        row = dict(g=g, base=at[dk])
        for what, k1, k0 in (("push", dk, dk[:1] + ("0",) + dk[2:]), ("lr", ("3e-4",) + dk[1:], dk), ("train", dk, ("-", "-", 0, dk[3]))):
            sub = [t for t in T if k1 in t[0] and k0 in t[0]]  # 20news: chỉ vài bộ con có chạy cấu hình dò thử
            row[what] = delta(*([t[1][t[0].index(k)] for t in sub] for k in (k1, k0)), [t[2] for t in sub]) + (len(sub),) if sub else None
            if sub and len(sub) < len(T):
                row["part"] = f" (cột self-play chỉ đo trên {len(sub)}/{len(T)} bộ con)"
        i, Zs = FUSE.index(dk[3]), [J[d][dk[:2]][1] for d in ds]  # mọi vòng chấm cùng số thứ tự cột thì mới so được
        row["round"] = [float(np.mean([auc_rows(fused(z, q, "few_")[i][None], y)[0] for z, y in zip(Zs, ys)])) for q in range(1, last + 1)]
        row["fuse"] = [at[dk[:3] + (f,)] for f in FUSE if f[0] != "trí nhớ"]
        tune.append(row)
        # ---- cơ chế: trung bình các bộ con
        mean = lambda c, D: {k: float(np.nanmean([m[k] for m in D_])) if not all(np.isnan(m[k]) for m in D_) else np.nan for D_ in [[mechanism(d, c, last) for d in D]] for k in D_[0]}  # noqa: E731
        mech[g] = (mean(dk[:2], ds), mean((dk[0], "0"), q_) if (q_ := [d for d in ds if (dk[0], "0") in J[d]]) else None)
        if g != "20news":
            z = Zs[0]
            c0, c1 = (auc_rows(z[k].astype(float).T, ys[0]) for k in ("col0", "col_last"))
            o = np.argsort(-np.abs(c1 - 50))[:8]
            colr.append(f"- {g}: " + "; ".join(f"{str(z['columns'][i])[:28]} {c0[i]:.0f} -> {c1[i]:.0f}" for i in o))
        # ---- gợi ý cho lần sau
        m, h, rd = mech[g][0], [], row["round"]
        clear = lambda x: 0 if x is None or abs(x[0]) <= max(2 * x[1], 1e-6) else np.sign(x[0])  # noqa: E731
        if row["push"]:
            if clear(row["push"]) > 0:
                h.append("self-play có lợi rõ: giữ, dò tiếp lam lớn hơn (3, 5)")
            elif clear(row["push"]) < 0:
                h.append("self-play làm giảm rõ: thử lam nhỏ hơn (0,3) hoặc chỉ đẩy hàng giả xa nhất")
            elif m["blind"] < .05:
                h.append("self-play gần như không có lực vì quá ít điểm mù: đổi cách viết hàng giả (viết lại nhiều cột hơn), chưa cần dò lam")
            elif abs(m["far_bl"] - m["far_an"]) > .25:
                h.append(f"có điểm mù nhưng không thấy lợi; hàng bị đẩy (xa {m['far_bl']:.2f}) nằm khác vùng bất thường thật (xa {m['far_an']:.2f}): cách viết hàng giả là chỗ cần sửa")
            else:
                h.append("có điểm mù, đúng vùng xa như bất thường, nhưng chưa thấy lợi: thử lam 5 hoặc nhiều bước hơn một lần, vẫn không lên thì đổi cách đẩy")
        if row["lr"]:
            h.append({1: "lr lớn hơn có lợi rõ: dò tiếp 1e-3", -1: "lr lớn hơn có hại rõ: giữ 5e-5 hoặc nhỏ hơn", 0: "đổi lr không khác rõ: không cần dò lr"}[int(clear(row["lr"]))])
        if max(rd) - min(rd) > 1:
            h.append("điểm còn tăng tới vòng cuối: thử thêm vòng" if int(np.argmax(rd)) == len(rd) - 1 else f"vòng tốt nhất là {int(np.argmax(rd)) + 1}, sau đó giảm: bớt vòng hoặc giảm lr")
        only_mem, only_model = at[("-", "-", 0, ("trí nhớ", 5, None))], at[dk[:3] + (FUSE[0],)]
        if only_mem > at[dk] + 1:
            h.append(f"chỉ trí nhớ ({only_mem:.1f}) còn hơn phương pháp ({at[dk]:.1f}): phần model đang kéo xuống, tăng trọng số trí nhớ hoặc sửa model")
        elif only_model > at[dk] + 1:
            h.append(f"chỉ model ({only_model:.1f}) còn hơn phương pháp ({at[dk]:.1f}): trí nhớ kéo xuống, giảm trọng số hoặc đổi cách đo khoảng cách")
        if m["none"] > .5:
            h.append(f"{100 * m['none']:.0f}% bất thường cả model lẫn trí nhớ đều không thấy: dò tham số khó cứu, cần tín hiệu mới")
        hint[g] = h
    o = np.argsort(-A)[:5]
    detail += ["", "5 tổ hợp cao nhất trên test: " + "; ".join(f"{A[i]:.1f} ({'SFT' if not keys[i][2] else f'lr {keys[i][0]} lam {keys[i][1]} vòng {keys[i][2]}'}, {fname(keys[i][3])})" for i in o)]
    detail.append(f"Trong {len(keys)} tổ hợp đã thử, {res[g]['over']} tổ hợp đạt từ {PAPER[g]} trở lên. Trung vị {np.median(A):.1f}.")
    # ---- so từng hàng bất thường với DiSPaT r3
    f = DP and DP / ds[0] / "seed42" / ("dispat_paper_r0.npz" if g == "lymphography" else "dispat_paper_r3.npz")
    if f and f.exists() and dk:
        z = np.load(f)
        if np.array_equal(z["y"], ys[0]):
            hit = lambda s: (s > np.quantile(s[ys[0] == 0], .9))[ys[0] == 1]  # noqa: E731
            h0, h1 = hit(z["nll"].astype(float)), hit(Ms[0][keys.index(dk)])
            detail.append(f"Ngưỡng báo nhầm 10%: DiSPaT (r3) bắt {h0.sum()}/{len(h0)} bất thường, mặc định của mình bắt {h1.sum()}: thêm {(h1 & ~h0).sum()}, mất {(h0 & ~h1).sum()}.")
    for d in ds:
        for lr, lam in conf:
            n = f"{d}_lr{lr}_lam{lam}"
            w = [x.split("CẢNH BÁO: ")[1].strip() for x in (O / f"{n}.log").read_text(errors="replace").splitlines() if "CẢNH BÁO" in x] if (O / f"{n}.log").exists() else []
            warn += [f"- {n}: {c} ({w.count(c)} lần)" for c in dict.fromkeys(w)]

num = lambda x: "-" if x is None else f"{x:.1f}"  # noqa: E731
L += ["", "# SELF-PLAY CÓ TRỌNG TÀI LÀ TRÍ NHỚ: kết quả", "", "| bộ | Hoàng (bài) | SFT | chỉ trí nhớ | SFT + trí nhớ | MẶC ĐỊNH | VALIDATION (nửa chọn, nửa chấm) | TRẦN khi dò | trần - Hoàng |", "|" + "---|" * 9]
for g, r in res.items():
    L.append(f"| {g}{f' (mới {r_s}/6 bộ con, chưa so được)' if g == '20news' and (r_s := r['sets']) < 6 else ''} | {r['hoang']} | {num(r['sft'])} | {num(r['mem'])} | {num(r['sftmem'])} | **{num(r['default'])}** | **{r['val']:.1f}** ± {r['sd']:.1f} | {r['top']:.1f} | {r['top'] - r['hoang']:+.1f} |")
if res:
    av = lambda k: np.mean([r[k] for r in res.values()]) if all(r[k] is not None for r in res.values()) else None  # noqa: E731
    L.append(f"| trung bình {len(res)} bộ | {num(av('hoang'))} | {num(av('sft'))} | {num(av('mem'))} | {num(av('sftmem'))} | **{num(av('default'))}** | **{num(av('val'))}** | {num(av('top'))} | {av('top') - av('hoang'):+.1f} |")
if tune:
    sg = lambda x: "-" if x is None else f"{x[0]:+.1f} ± {x[1]:.1f}" + (" RÕ" if abs(x[0]) > max(2 * x[1], 1e-6) else "")  # noqa: E731
    L += ["", "## Self-play có lợi không? Dò tham số có đáng không?", "",
          "Mỗi cột chỉ đổi MỘT thứ so với cấu hình gốc. Số sau ± là sai số do tập test ít hàng; RÕ = lớn hơn hai lần sai số đó. Chỉ 1 seed nên chưa tính dao động giữa các lần train.", "",
          "| bộ | gốc | self-play: đẩy trừ không đẩy | cả quá trình train trừ SFT | lr 3e-4 trừ lr 5e-5 | đổi vòng: thấp nhất - cao nhất | đổi cách cộng điểm: thấp nhất - cao nhất |", "|" + "---|" * 7]
    L += [f"| {q['g']}{q.get('part', '')} | {q['base']:.1f} | {sg(q['push'])} | {sg(q['train'])} | {sg(q['lr'])} | {min(q['round']):.1f} - {max(q['round']):.1f} | {min(q['fuse']):.1f} - {max(q['fuse']):.1f} |" for q in tune]
    for what, ten in (("push", "Self-play"), ("lr", "Tăng lr")):
        x = [q[what] for q in tune if q[what]]
        if x:
            up, down = sum(a > max(2 * b, 1e-6) for a, b, _ in x), sum(-a > max(2 * b, 1e-6) for a, b, _ in x)
            L += ["", f"- {ten}: trung bình {np.mean([a for a, *_ in x]):+.2f} trên {len(x)} bộ; tăng rõ {up} bộ, giảm rõ {down} bộ, còn lại nằm trong mức nhiễu."]
    wide = [q["g"] for q in tune if max([max(q["round"]) - min(q["round"]), max(q["fuse"]) - min(q["fuse"])] + ([abs(q["lr"][0])] if q["lr"] else [])) > 2]
    L += ["", f"- Nhạy với tham số (đổi lr, vòng hoặc cách cộng làm lệch hơn 2 điểm): {', '.join(wide) if wide else 'không bộ nào'}."]
L += ["", "Cấu hình đạt trần:"] + [f"- {g}: " + ("SFT" if not r["topk"][2] else f"lr {r['topk'][0]}, lam {r['topk'][1]}, vòng {r['topk'][2]}") + f", {fname(r['topk'][3])} (chọn trong {r['n']} tổ hợp)" for g, r in res.items()]
if mech:
    pc = lambda x: "-" if np.isnan(x) else f"{100 * x:.0f}"  # noqa: E731
    f2 = lambda x: "-" if x is None or np.isnan(x) else f"{x:.2f}"  # noqa: E731
    L += ["", "## Cơ chế: self-play đã làm gì với model?", "", "| bộ | NLL tăng so với SFT: bất thường / thường | nếu không đẩy | điểm mù % | độ xa: hàng bị đẩy / bất thường thật / test thường |", "|" + "---|" * 5]
    L += [f"| {g} | {m['up_an']:+.2f} / {m['up_no']:+.2f} | " + (f"{n['up_an']:+.2f} / {n['up_no']:+.2f}" if n else "-") + f" | {pc(m['blind'])} | {f2(m['far_bl'])} / {f2(m['far_an'])} / {f2(m['far_no'])} |" for g, (m, n) in mech.items()]
    L += ["", "Đẩy đúng thì số bên bất thường phải tăng nhiều hơn số bên thường, và nhiều hơn khi không đẩy (đơn vị: độ rộng điểm của hàng thật). Độ xa 0 tới 1: 1 là xa mọi hàng thật. Hàng bị đẩy nên nằm gần mức của bất thường thật.",
          "", "### Model và trí nhớ bù cho nhau không? (ngưỡng báo nhầm 10%)", "", "| bộ | cả hai bắt | chỉ model bắt | chỉ trí nhớ bắt | không ai bắt | tương quan trên hàng thường |", "|" + "---|" * 6]
    L += [f"| {g} | {100 * m['both']:.0f}% | {100 * m['model']:.0f}% | {100 * m['mem']:.0f}% | {100 * m['none']:.0f}% | {m['corr']:.2f} |" for g, (m, _) in mech.items()]
    if colr:
        L += ["", "### Cột nào tách được bất thường (AUC của NLL riêng cột đó, SFT -> vòng cuối; dưới 50 là ngược chiều)", ""] + colr
    L += ["", "## GỢI Ý CHO LẦN CHẠY SAU (tự động)", "", "Dựa trên nhãn test nên chỉ để định hướng, không phải kết quả. 1 seed: gợi ý nào quan trọng thì phải kiểm lại bằng seed khác.", ""] + [f"- {g}: " + "; ".join(h or ["không có gì nổi bật"]) + "." for g, h in hint.items()]
L += ["", "Cách đọc: MẶC ĐỊNH không nhìn nhãn. VALIDATION cần nhãn của một nửa tập test để chọn, rồi chấm trên nửa chưa dùng: công bằng hơn TRẦN, nhưng vào bài phải ghi là có dùng nhãn để chọn. TRẦN chọn bằng chính nhãn test nên lạc quan; thử càng nhiều tổ hợp trên bộ ít bất thường (ecoli 9, lympho 6) thì càng lạc quan.",
      "MẶC ĐỊNH = " + f"lr {DEFAULT[0]}, lam {DEFAULT[1]}, vòng cuối, {fname(DEFAULT[3])}.", "", "## Kết luận tự động", ""]
for g, r in res.items():
    ge = lambda x: x is not None and x >= r["hoang"] - .05  # noqa: E731
    L.append(f"- {g}: " + ("ĐẠT cả khi chọn công bằng" if ge(r["val"]) or ge(r["default"]) else "chỉ đạt khi chọn theo test" if ge(r["top"]) else f"CHƯA đạt, kể cả trần (thiếu {r['hoang'] - r['top']:.1f})")
             + ("" if r["push"] is None else f". Self-play (đẩy so với không đẩy): {r['push']:+.2f} " + ("có lợi" if r["push"] > .3 else "có hại" if r["push"] < -.3 else "gần như không đổi")))
L += ["", "## Từng bộ, từng cấu hình"] + detail + ["", "## Cảnh báo", ""] + (warn or ["- không có"])
L += ["", "## Thời gian và GPU", "", "| việc | phút | viết | train | chấm | bộ nhớ đỉnh GB |", "|" + "---|" * 6]
every = sorted((j for d in J.values() for j, _ in d.values()), key=lambda j: -j["minutes"])
L += [f"| {j['name']} | {j['minutes']:.0f} | " + " | ".join(f"{j['clock'][k]:.0f}" for k in ("viết", "train", "chấm")) + f" | {j['peak_gb']:.0f} |" for j in every]
if (O / "gpu.csv").exists():
    G = [x.split(",") for x in (O / "gpu.csv").read_text().splitlines()]
    for g in sorted({x[1] for x in G}):
        q = [x for x in G if x[1] == g]
        try:
            w, m, top, n = (np.array([float(x[i]) for x in q]) for i in (2, 3, 4, 5))
        except (ValueError, IndexError):
            continue
        L += ["", f"GPU {g}: công suất TB {w.mean():.0f} W trên tối đa {top.max():.0f} W, bộ nhớ dùng TB {m.mean() / 1024:.0f} GB, cao nhất {m.max() / 1024:.0f} GB, TB {n.mean():.1f} việc cùng lúc, {100 * (n <= 2).mean():.0f}% thời gian chỉ còn từ 2 việc trở xuống."]
    L += ["", "Công suất thấp mà bộ nhớ còn nhiều: lần sau tăng SLOTS. Nhiều thời gian chỉ còn 1-2 việc: cho việc dài nhất chạy sớm hơn."]
L += ["", "Trong download.zip: mỗi việc có .log (từng bước), .jsonl (đường train, số đo hàng giả, ví dụ hàng giả), .json (tóm tắt), .npz (điểm từng hàng, NLL từng cột trước và sau, từng hàng giả: độ xa, NLL, đích). gpu.csv: công suất và bộ nhớ mỗi phút."]
text = "\n".join(L) + "\n"
(O / "REPORT.md").write_text(text, encoding="utf-8")
print(text, flush=True)
n, tmp, left = 0, Path(f"{Z}.tmp"), []
with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as f:
    for q in [Path(sys.argv[3]), *(q for e in ("REPORT.md", "gpu.csv", "*.json", "*_lam*.log", "*.jsonl", "*.npz", "sft_*.log") for q in sorted(O.glob(e)))]:
        if not q.exists():
            continue
        if n + q.stat().st_size > 19e6:
            left.append(q.name)
            continue
        n += q.stat().st_size
        f.write(q, q.name)
os.replace(tmp, Z)
print(f"{Z}: {Z.stat().st_size / 1e6:.1f} MB" + (f", bỏ bớt vì quá 19 MB: {', '.join(left)}" if left else ""))
