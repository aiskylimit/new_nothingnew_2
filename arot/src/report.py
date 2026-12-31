"""Đọc số liệu thô trong thư mục output rồi viết REPORT.md và tables/*.csv. Chạy bằng CPU, chạy lại lúc nào cũng được.

    python src/report.py <thư mục output/analyze>
"""
import json
import os
import sys
import traceback
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import average_precision_score

OUT = Path(sys.argv[1]).resolve()
TAB = OUT / "tables"
TAB.mkdir(parents=True, exist_ok=True)
COLS = ["fakejob", "lymphography", "seismic", "vifd", "20news", "ecoli"]
PAPER = pd.read_csv(Path(__file__).with_name("paper_tables.csv"))  # Bảng 1, 2, 3 in trong bài DiSPaT
ORDER = ["raw", "sft", "sft_paper", "sft_cont", "dispat", "dispat_paper", "arot_w", "arot", "otsp", "arot_flat", "arot_orig", "otsp_flat"]
NAME = {"raw": "SmolLM gốc", "sft": "SFT (= AnoLLM)", "sft_cont": "SFT train tiếp", "dispat": "DiSPaT", "dispat_paper": "DiSPaT, cấu hình của tác giả", "sft_paper": "SFT, cấu hình của tác giả", "arot_w": "AROT có trọng số từng token", "arot": "AROT của thầy (đã sửa)",
        "otsp": "OT self-play", "arot_flat": "AROT, chi phí phẳng", "arot_orig": "AROT loss gốc (14)", "otsp_flat": "OT self-play, trọng số đều"}
KIND = {"nll": "NLL", "ot": "OT", "otv": "OT-số", "ratio": "Tỉ lệ"}
# dòng kết quả chính -> (model, cách chấm), chọn TRƯỚC khi có kết quả. AROT báo cả hai bản: chấm thường và chấm OT, cùng một model
MAIN_SCORE = {"sft": ("sft", "NLL"), "sft_cont": ("sft_cont", "NLL"), "dispat": ("dispat", "NLL"), "dispat_paper": ("dispat_paper", "NLL"), "sft_paper": ("sft_paper", "NLL"), "arot_w": ("arot_w", "NLL"), "arot": ("arot", "NLL"), "arot_ot_score": ("arot", "OT-số"),
              "otsp": ("otsp", "Tỉ lệ")}
md, errors = [], []


def auc(y, s):
    r, n1 = rankdata(s), int(y.sum())
    return 100 * (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1))


def f1(y, s):  # như code gốc: lấy đúng số bất thường làm ngưỡng
    return 100 * y[np.argsort(-s, kind="stable")[:int(y.sum())]].mean()


def ap(y, s):
    return 100 * average_precision_score(y, s)


def table(df, name, digits=2, show=None):
    df.to_csv(TAB / f"{name}.csv", index=False)
    d = df if show is None else df.head(show)
    if not len(d):
        return md.append("(chưa có số liệu)\n")

    def cell(v):
        return "-" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{digits}f}" if isinstance(v, (float, np.floating)) else str(v).replace("|", "/")
    md.append("| " + " | ".join(map(str, d.columns)) + " |\n" + "|---" * d.shape[1] + "|")
    md.extend("| " + " | ".join(cell(v) for v in r) + " |" for r in d.itertuples(index=False))
    md.append(f"\nĐầy đủ: `tables/{name}.csv`\n")


def section(title):
    def deco(fn):
        md.append(f"\n## {title}\n")
        try:
            fn()
        except Exception as e:  # một mục hỏng không được làm mất các mục khác
            errors.append(title)
            md.append(f"(LỖI MỤC NÀY: {type(e).__name__}: {e})")
            traceback.print_exc()
        return fn
    return deco


def jsonl(f):
    r = []
    for line in open(f, encoding="utf-8"):
        try:
            r.append(json.loads(line))
        except json.JSONDecodeError:
            pass  # dòng cuối ghi dở
    return r


# ---------- nạp số liệu ----------
S = {}  # (bộ, seed, phương pháp, vòng) -> npz
for f in sorted((OUT / "scores").glob("*/seed*/*.npz")):
    if f.name.startswith("tmp_"):
        continue
    m, _, r = f.stem.rpartition("_r")
    m, r = (m, int(r)) if m and r.isdigit() else (f.stem, 0)
    try:
        S[f.parts[-3], int(f.parts[-2][4:]), m, r] = dict(np.load(f))
    except Exception as e:  # noqa: BLE001
        print("bỏ qua", f, e)
LAST = {}
for d, s, m, r in S:
    LAST[d, s, m] = max(r, LAST.get((d, s, m), 0))
FIN = {(d, s, m): S[d, s, m, r] for (d, s, m), r in LAST.items() if "col_nll" in S[d, s, m, r]}  # chỉ model đã xong vòng cuối
RUNS = sorted({(d, s) for d, s, _ in FIN})
T = {}  # log train
for f in sorted((OUT / "train").glob("*/seed*/*.jsonl")):
    m, _, r = f.stem.rpartition("_r")
    m, r = (m, int(r)) if m and r.isdigit() else (f.stem, 0)
    if "_gen" not in f.stem:
        T[f.parts[-3], int(f.parts[-2][4:]), m, r] = jsonl(f)


def sc(z, kind):
    return z["nll_official"].mean(1) if kind == "nll" else z.get(kind)


RAW = {d: z for (d, _, m), z in sorted(FIN.items(), reverse=True) if m == "raw"}  # SmolLM gốc không phụ thuộc seed, chấm cùng hàng và cùng hoán vị
OTHER_ROWS = {k for k in FIN if k[0].startswith("20news") and k[2] in ("dispat_paper", "arot_w", "sft_paper")}  # chạy trên mẫu 20news của tác giả: khác hàng với các phương pháp kia
for (d, s, m), z in FIN.items():
    if (d, s, m) in OTHER_ROWS:
        continue
    raw, b = RAW.get(d), FIN.get((d, s, "sft"))
    if m != "raw" and raw is not None and b is not None and len(raw["y"]) == len(z["y"]) == len(b["y"]):
        # điểm tỉ lệ: z(log p gốc / p SFT) + z(log p SFT / p model); chuẩn hoá bằng hàng train, không dùng nhãn hay hàng test
        t = np.zeros(len(z["y"]))
        for new, old in ((b, raw), (z, b)):
            tr = new["train_nll"].astype(float) - old["train_nll"]
            if tr.std() > 1e-9:
                t += (new["nll"].astype(float) - old["nll"] - tr.mean()) / tr.std()
        z["ratio"] = t


METRICS = {"AUC-ROC": auc, "F1": f1, "AUC-PR": ap}


def final_results():
    """{metric: {điểm: {phương pháp: {bộ: {mean, std, seeds}}}}}, đơn vị %, vòng cuối. 20news là trung bình 6 bộ con."""
    res = {}
    for name, fn in METRICS.items():
        for kind in KIND:
            for m in ORDER:
                v = defaultdict(dict)
                for (d, s, q), z in FIN.items():
                    if q == m and sc(z, kind) is not None:
                        v[d][s] = float(fn(z["y"].astype(int), sc(z, kind)))
                news = [v.get(f"20news-{i}", {}) for i in range(6)]
                for s in set.intersection(*map(set, news)):
                    v["20news"][s] = float(np.mean([w[s] for w in news]))
                for s in set.intersection(*[set(v.get(c, {})) for c in COLS]):
                    v["average"][s] = float(np.mean([v[c][s] for c in COLS]))
                cell = {d: dict(mean=round(float(np.mean(list(w.values()))), 2), std=round(float(np.std(list(w.values()), ddof=1)), 2) if len(w) > 1 else None,
                                seeds={str(s): round(x, 2) for s, x in sorted(w.items())}) for d, w in sorted(v.items()) if w}
                if cell:
                    res.setdefault(name, {}).setdefault(KIND[kind], {})[m] = cell
    return res


RES = final_results()
for k in OTHER_ROWS:  # các mục sau so từng hàng giữa các phương pháp nên không được dùng
    del FIN[k]
MAIN = {k: {r: v[q][m] for r, (m, q) in MAIN_SCORE.items() if v.get(q, {}).get(m)} for k, v in RES.items()}
(OUT / "results.json").write_text(json.dumps(dict(
    note="Kết quả vòng cuối, đơn vị %. AUC-ROC, F1, AUC-PR ứng với Bảng 1, 2, 3 của bài DiSPaT. NLL là cách chấm của bài, so công bằng giữa các phương pháp. "
         "main_score là cách chấm chọn trước cho mỗi phương pháp; không chọn lại cách chấm sau khi xem kết quả test.",
    main_score=MAIN_SCORE, main=MAIN,
    model="SmolLM-360M", methods={m: NAME[m] for m in ORDER}, columns=COLS + ["average"],
    seeds_done={m: {str(s): sorted(d for d, t, q in FIN if q == m and t == s) for s in sorted({t for _, t, q in FIN if q == m})} for m in ORDER},
    results=RES,
    paper={k: {v[1]: dict(zip(COLS + ["average"], map(float, v[2:]))) for v in g.itertuples(index=False)} for k, g in PAPER.groupby("metric", sort=False)},
), ensure_ascii=False, indent=1), encoding="utf-8")


def show(c):
    return "-" if c is None else f"{c['mean']:.1f}" + ("" if c["std"] is None else f" ± {c['std']:.1f}")


def table1(name):
    return [[NAME[m], kind, *[show(cell.get(c)) for c in COLS + ["average"]]]
            for m in ORDER for kind in KIND.values() for cell in [RES.get(name, {}).get(kind, {}).get(m)] if cell]


@section("1. Bảng 1 (AUC-ROC), Bảng 2 (F1), Bảng 3 (AUC-PR) ở vòng cuối")
def _():
    md.append("Dòng có chữ [bài] là số in trong bài DiSPaT, chỉ để tham khảo; các dòng còn lại là kết quả của lần chạy này. Trung bình ± độ lệch giữa các seed. 20news là trung bình 6 bộ con, chỉ hiện khi đủ 6. Cách chấm:\n\n"
              "- `NLL`: của bài. So dòng NLL với nhau là so công bằng phần train.\n- `OT`: chi phí vận chuyển mức token, C là công thức (5) của bản thảo.\n"
              "- `OT-số`: như OT nhưng ở ô số, C là chênh lệch giá trị thật (0,51 gần 0,52).\n- `Tỉ lệ`: phần model học thêm so với SmolLM gốc và so với SFT, thay vì xác suất tuyệt đối.\n\n"
              "Cách chấm chính của từng phương pháp được chọn trước: OT self-play dùng Tỉ lệ, còn lại dùng NLL. AROT có thêm bản chấm OT (OT-số), cùng một model. "
              "Muốn nói lợi ích đến từ TRAIN thì phải so với SFT train tiếp ở CÙNG cách chấm.\n")
    md.append("\n**Tóm tắt: kết quả chính của từng phương pháp**\n")
    table(pd.DataFrame([[name, NAME[m], q, *[show(MAIN[name][r].get(c)) for c in COLS + ["average"]]] for name in MAIN for r, (m, q) in MAIN_SCORE.items() if r in MAIN[name]],
                       columns=["Metric", "Phương pháp", "Điểm", *COLS, "TB"]), "main_results")
    for i, name in enumerate(METRICS, 1):
        rows = [["[bài] " + v[1], "NLL" if "LLM" in v[1] or "DiSPaT" in v[1] else "riêng", *[f"{x:.1f}" for x in v[2:]]]
                for v in PAPER[PAPER.metric == name].itertuples(index=False)]
        md.append(f"\n**Bảng {i}: {name}**\n")
        table(pd.DataFrame(rows + table1(name), columns=["Phương pháp", "Điểm", *COLS, "TB"]), "table1_" + name.lower().replace("-", "_"))


@section("2. Chênh lệch theo cặp, có khoảng tin cậy")
def _():
    md.append("Lấy mẫu lại các hàng test 500 lần, hai model dùng đúng cùng hàng. Khoảng không chứa 0 thì chênh lệch rõ với tập test này. "
              "Khoảng này chưa tính dao động giữa các seed.\n\n"
              "- `dispat − sft_cont`: self-play f-divergence có ích hơn train lâu không.\n- `arot − sft_cont`: idea của thầy có ích hơn train lâu không.\n"
              "- `arot − arot_flat`: hình học của chi phí OT có giá trị không.\n"
              "- `otsp − sft_cont`, `otsp − dispat`: OT self-play có hơn không.\n- `otsp − otsp_flat`: lợi ích là của OT hay chỉ của cách đẩy mới.\n")
    pairs = [("sft_cont", "sft"), ("dispat", "sft"), ("dispat", "sft_cont"), ("dispat_paper", "sft_cont"), ("dispat_paper", "dispat"), ("arot_w", "sft"), ("arot_w", "sft_paper"), ("dispat_paper", "sft_paper"), ("arot_w", "dispat_paper"), ("arot", "sft"), ("arot", "sft_cont"), ("arot", "dispat"), ("arot", "arot_flat"), ("arot", "arot_orig"),
             ("otsp", "sft_cont"), ("otsp", "dispat"), ("otsp", "arot"), ("otsp", "otsp_flat")]
    todo = [(*x, "nll", "nll") for x in pairs] + [("arot", "sft_cont", "otv", "nll"), ("arot", "sft_cont", "otv", "otv"), ("otsp", "sft_cont", "ratio", "nll"), ("otsp", "sft_cont", "ratio", "ratio"),
                                                  ("otsp", "dispat", "ratio", "ratio")]
    rows = []
    for d, s in RUNS:
        for p, q, kp, kq in todo:
            if (d, s, p) in FIN and (d, s, q) in FIN and sc(FIN[d, s, p], kp) is not None and sc(FIN[d, s, q], kq) is not None:
                y, a, b = FIN[d, s, p]["y"].astype(int), sc(FIN[d, s, p], kp), sc(FIN[d, s, q], kq)
                rng, n0, n1, o = np.random.default_rng(1), np.where(y == 0)[0], np.where(y == 1)[0], []
                for _ in range(500):
                    i = np.r_[rng.choice(n0, len(n0)), rng.choice(n1, len(n1))]
                    o.append(auc(y[i], a[i]) - auc(y[i], b[i]))
                lo, hi = np.quantile(o, [.025, .975])
                rows.append([d, s, f"{p} − {q}" + ("" if kp == kq == "nll" else f" ({KIND[kp]} − {KIND[kq]})"), auc(y, a) - auc(y, b), lo, hi, "hơn" if lo > 0 else "kém" if hi < 0 else "chưa rõ"])
    df = pd.DataFrame(rows, columns=["Bộ", "seed", "Cặp", "Chênh AUC", "Thấp", "Cao", "Đọc"])
    df.to_csv(TAB / "paired_diff.csv", index=False)
    if len(df):
        g = df.groupby("Cặp", sort=False)
        table(pd.DataFrame(dict(TB=g["Chênh AUC"].mean(), hơn=g["Đọc"].apply(lambda v: int((v == "hơn").sum())), kém=g["Đọc"].apply(lambda v: int((v == "kém").sum())),
                                tổng=g.size())).reset_index(), "paired_summary")
        md.append("Từng bộ và seed: `tables/paired_diff.csv`\n")


@section("3. AUC theo từng vòng self-play")
def _():
    rows = []
    for d, s in RUNS:
        for m in ORDER[2:]:
            r = [k[3] for k in S if k[:3] == (d, s, m)]
            if r:
                rows.append([d, s, m, *[auc(S[d, s, m, k]["y"].astype(int), sc(S[d, s, m, k], "nll")) if (d, s, m, k) in S else None for k in range(max(r) + 1)]])
    n = max([len(r) for r in rows], default=3) - 3
    table(pd.DataFrame([r + [None] * (n + 3 - len(r)) for r in rows], columns=["Bộ", "seed", "Phương pháp", *[f"vòng {i}" for i in range(n)]]), "by_round")
    md.append("Các vòng giữa chấm 5 hoán vị, vòng cuối 21, nên chênh nhỏ giữa vòng cuối và vòng trước có thể do cách chấm. Riêng dispat_paper và arot_w chấm 21 ở mọi vòng.\n")


# AUC của chính tác giả ở từng vòng (split 0, 1 seed), đọc từ kho HuggingFace của họ; None: họ không để số
AUTHOR = {"ecoli": [84.49, 95.53, 96.75, 95.60], "vifd": [64.18, 57.06, 53.20, 44.44], "seismic": [None, 75.68], "lymphography": [100.0], "fakejob": [88.27],
          "20news-0": [89.78, 90.33], "20news-1": [91.12], "20news-2": [92.76], "20news-3": [83.92], "20news-4": [94.35], "20news-5": [92.87]}
AUTHOR_ROUND = {"ecoli": 2, "vifd": 0, "seismic": 1, "lymphography": 0, "fakejob": 0, "20news-0": 1, **{f"20news-{i}": 0 for i in range(1, 6)}}  # vòng tác giả dùng


@section("3b. DiSPaT train lại theo cấu hình của tác giả, và AROT có trọng số trên cùng cấu hình")
def _():
    md.append("AUC-ROC từng vòng, mình và tác giả. `*` là vòng tác giả lấy làm kết quả. Ở 20news họ giữ vòng có AUC test cao nhất, nên cột này chỉ để đối chiếu, "
              "không dùng để so với phương pháp khác: so hai phương pháp thì lấy cùng vòng, chọn trước. Hai lần chạy cùng cấu hình của chính tác giả trên ecoli lệch tới 5,8 điểm.\n")
    rows = []
    two = ("dispat_paper", "arot_w")
    for d, s in sorted({k[:2] for k in S if k[2] in two}):
        base = S.get((d, s, "sft_paper", 0)) or S.get((d, s, "sft", 0))
        start = None if base is None else auc(base["y"].astype(int), sc(base, "nll"))
        for k in sorted({q[3] for q in S if q[:2] == (d, s) and q[2] in two}):
            w = AUTHOR.get(d, [])
            a, c = (auc(S[d, s, m, k]["y"].astype(int), sc(S[d, s, m, k], "nll")) if (d, s, m, k) in S else None for m in two)
            b = w[k] if k < len(w) else None
            rows.append([d, s, f"{k}{'*' if AUTHOR_ROUND.get(d) == k else ''}", start, a, b, None if None in (a, b) else a - b, c, None if None in (a, c) else c - a])
    table(pd.DataFrame(rows, columns=["Bộ", "seed", "vòng", "SFT xuất phát", "DiSPaT mình", "DiSPaT tác giả", "chênh", "AROT có trọng số", "AROT − DiSPaT mình"]), "dispat_reproduce")


@section("3c. AROT có trọng số: có tìm ra chỗ sai và chuyển đi không?")
def _():
    md.append("Trung bình nửa đầu và nửa sau mỗi vòng, trên các token trong ô có bằng chứng.\n\n"
              "- `chuyển`: phần xác suất của đối thủ bị coi là sai và chuyển đi. Gần 0 thì phương pháp đang chạy y như SFT.\n"
              "- `% token bị chuyển`: tỉ lệ token có hơn 5% xác suất bị chuyển.\n- `KL đầu`, `KL sau`: khoảng cách tới đích; phải giảm trong vòng.\n"
              "- `bằng chứng`: số hàng train làm chứng (trung vị).\n- `NLL thường, tăng`: NLL của hàng thường chưa thấy ở cuối trừ đầu vòng; tăng mạnh là đẩy quá tay.\n\n"
              "Ví dụ token bị chuyển nhiều nhất: `tables/push_examples.csv`.\n")
    rows, ex = [], []
    for (d, s, m, r), log in sorted(T.items()):
        if m != "arot_w":
            continue
        tr, q = [x for x in log if x["kind"] == "train" and x.get("push_kl") is not None], [x for x in log if x["kind"] == "quick"]
        if tr:
            h = max(1, len(tr) // 2)
            avg = lambda part, key: float(np.mean([x[key] for x in part]))  # noqa: E731
            rows.append([d, s, r, avg(tr, "push_moved"), 100 * avg(tr, "push_share"), avg(tr[:h], "push_kl"), avg(tr[-h:], "push_kl"), avg(tr, "push_n"), avg(tr, "push_tokens"),
                         q[-1]["q_nll_normal"] - q[0]["q_nll_normal"] if q else None])
        ex += [[d, s, r, x["step"], *i.values()] for x in log if x["kind"] == "push_examples" for i in x["items"]]
    table(pd.DataFrame(rows, columns=["Bộ", "seed", "vòng", "chuyển", "% token bị chuyển", "KL đầu", "KL sau", "bằng chứng", "phần token xét", "NLL thường, tăng"]), "push_mechanism", 3)
    pd.DataFrame(ex, columns=["bộ", "seed", "vòng", "bước", "cột", "token thật", "từ", "sang", "lượng chuyển", "bằng chứng", "p từ", "p sang"]).to_csv(TAB / "push_examples.csv", index=False)


def boot(y, a, b, n=1000):
    """Khoảng tin cậy 95% của AUC(b) − AUC(a), lấy lại mẫu hàng test theo từng nhãn."""
    g, i0, i1 = np.random.default_rng(0), np.where(y == 0)[0], np.where(y == 1)[0]
    v = []
    for _ in range(n if len(y) < 5000 else 200):
        q = np.r_[g.choice(i0, len(i0)), g.choice(i1, len(i1))]
        v.append(auc(y[q], b[q]) - auc(y[q], a[q]))
    return np.percentile(v, [2.5, 97.5])


@section("3e. Các lần thử siêu tham số của AROT có trọng số")
def _():
    md.append("AUC từng vòng của mỗi lần thử. Chọn tham số bằng cột AUC này là chọn bằng nhãn test, nên số tốt nhất sẽ hơi lạc quan; hãy chọn MỘT bộ tham số chung cho mọi bộ dữ liệu.\n\n"
              "`NLL thường`: vòng cuối, thấp là model hiểu hàng thường tốt hơn.\n")
    rows, now = [], {}
    for (d, s, m, r), z in S.items():
        if m == "arot_w":
            now.setdefault((d, s), {})[r] = z
    tried = [(d, s, "đang dùng", v) for (d, s), v in now.items()]
    for f in sorted((OUT / "tried").glob("*/seed*/*")):
        v = {int(q.stem.rpartition("_r")[2]): dict(np.load(q)) for q in f.glob("arot_w_r*.npz")}
        if v:
            tried.append((f.parts[-3], int(f.parts[-2][4:]), f.name, v))
    for d, s, name, v in sorted(tried, key=lambda q: q[:3]):
        z = v[max(v)]
        rows.append([d, s, name, *[auc(v[r]["y"].astype(int), sc(v[r], "nll")) if r in v else None for r in range(4)], sc(z, "nll")[z["y"] == 0].mean()])
    table(pd.DataFrame(rows, columns=["Bộ", "seed", "tham số", "vòng 0", "vòng 1", "vòng 2", "vòng 3", "NLL thường"]), "arot_w_tried")


@section("3d. Vì sao DiSPaT và AROT có trọng số hơn kém nhau? Lần theo từng khâu")
def _():
    from common import load_split
    md.append("Hai phương pháp cùng SFT xuất phát, cùng lr, batch, số bước, số vòng; lấy vòng cuối. Đọc lần lượt từ khâu 1; khâu nào hỏng thì các khâu sau không nói lên gì về ý tưởng.\n\n"
              "**Chỉ có 1 seed và không có nhánh `chỉ train tiếp SFT` ở cấu hình này**, nên phần tăng so với SFT xuất phát có thể chỉ do train thêm. "
              "Muốn nói `nhờ self-play` thì hàng giả phải có gradient (khâu 1) và model phải phân biệt hàng giả tốt lên (khâu 2).\n")
    D, A = "dispat_paper", "arot_w"
    k1, k2, k3, k4, k5, notes = [], [], [], [], [], []
    done = sorted({k[:2] for k in S if k[2] == D} & {k[:2] for k in S if k[2] == A})
    for d, s in done:
        base = S.get((d, s, "sft_paper", 0)) or S.get((d, s, "sft", 0))
        zd, za = (S[d, s, m, LAST[d, s, m]] for m in (D, A))
        if base is None or not len(base["y"]) == len(zd["y"]) == len(za["y"]):
            continue
        y, b, x, w = base["y"].astype(int), sc(base, "nll"), sc(zd, "nll"), sc(za, "nll")
        # khâu 1: phần phủ định có gradient không
        ld, la = ([q for r in range(LAST[d, s, m] + 1) for q in T.get((d, s, m, r), [])] for m in (D, A))
        avg = lambda log, key: (lambda v: float(np.mean(v)) if v else None)([q[key] for q in log if q.get("kind") == "train" and q.get(key) is not None])  # noqa: E731
        ratio = lambda p, q: None if p is None or not q else p / q  # noqa: E731
        fake, gd, ga = avg(ld, "fake_active"), ratio(avg(ld, "g_fake"), avg(ld, "g_real")), ratio(avg(la, "g_push"), avg(la, "g_learn"))
        k1.append([d, s, None if fake is None else 100 * fake, gd, avg(ld, "g_cos"), avg(la, "push_moved"), ga, avg(la, "g_push_cos"), avg(la, "push_true")])
        # khâu 2: có nhận ra hàng do chính model sinh không
        f, gain = OUT / "probe_paper" / d / f"seed{s}" / "fakes_scores.npz", {}
        if f.exists():
            z = np.load(f)
            for k in sorted({int(q.split("|")[1]) for q in z.files}):
                v = [auc(np.repeat([0, 1], len(z[f"{m}|{k}|chosen|nll"])), np.r_[z[f"{m}|{k}|chosen|nll"], z[f"{m}|{k}|rejected|nll"]]) for m in ("sft", D, A)]
                gain[k] = v
                k2.append([d, s, k, *v])
        # khâu 3: NLL dịch đi đâu; tăng AUC là nhờ hàng thường hay hàng bất thường
        for m, v, z in ((D, x, zd), (A, w, za)):
            mix = [auc(y, np.where(y == c, v, b)) - auc(y, b) for c in (0, 1)]
            dl = v - b
            k3.append([d, s, m, auc(y, b), auc(y, v), *boot(y, b, v), float((z["train_nll"] - base["train_nll"]).mean()), dl[y == 0].mean(), dl[y == 1].mean(), *mix, float(spearmanr(b[y == 0], v[y == 0])[0])])
        diff, ci = auc(y, w) - auc(y, x), boot(y, x, w)
        k4.append([d, s, auc(y, x), auc(y, w), diff, *ci, float(spearmanr(x, w)[0]), float(spearmanr(x[y == 1], w[y == 1])[0])])
        # khâu 4: cột nào gây ra chênh lệch (thay riêng cột đó vào điểm SFT xuất phát)
        if all("col_nll" in z for z in (base, zd, za)):
            c0, c1, c2 = (np.nan_to_num(z["col_nll"].astype(float)) for z in (base, zd, za))
            tot, push = c0.sum(1), defaultdict(list)
            for q in la:
                if q.get("kind") == "push_columns":
                    for c, v in q["items"].items():
                        push[c].append(v[0])
            for j, c in enumerate(map(str, base["columns"])):
                e = [auc(y, tot - c0[:, j] + q[:, j]) - auc(y, tot) for q in (c1, c2)]
                k5.append([d, s, c, auc(y, c0[:, j]), *e, e[1] - e[0], float(np.mean(push[c])) if push[c] else None])
        # hàng nào hai phương pháp xếp khác nhau nhất
        root = Path(os.environ["AROT_BASE"]) / "work"
        try:
            Xte = load_split(d, root / ("dataset_author" if d.startswith("20news") else "dataset"))[1]
        except Exception:  # noqa: BLE001  viết báo cáo ở máy không có dữ liệu thì chỉ thiếu nội dung hàng
            Xte = []
        rk = [100 * rankdata(v) / len(y) for v in (b, x, w)]
        g = (rk[2] - rk[1]) * np.where(y == 1, 1, -1)
        rows = [[lab, int(i), int(y[i]), g[i], *[r[i] for r in rk], " | ".join(f"{c}={str(v)[:150]}" for c, v in Xte.iloc[i].items())[:1200] if len(Xte) == len(y) else ""]
                for lab, idx in (("AROT xếp đúng hơn", np.argsort(-g)[:20]), ("DiSPaT xếp đúng hơn", np.argsort(g)[:20])) for i in idx]
        pd.DataFrame(rows, columns=["nhóm", "hàng", "bất thường", "chênh hạng %", "hạng % SFT", "hạng % DiSPaT", "hạng % AROT", "nội dung"]).to_csv(TAB / f"rows_{d}_{s}_arot_w_vs_dispat.csv", index=False, float_format="%.2f")
        # đọc số thành lời, theo luật cố định viết trước khi có kết quả
        t = [f"**{d}** (seed {s}): DiSPaT {auc(y, x):.1f}, AROT {auc(y, w):.1f}, SFT xuất phát {auc(y, b):.1f}."]
        t.append("Khoảng tin cậy của chênh lệch chứa 0: chưa đủ để nói bên nào hơn." if ci[0] <= 0 <= ci[1] else f"{'AROT' if diff > 0 else 'DiSPaT'} hơn, khoảng tin cậy không chứa 0 (mới 1 seed).")
        if fake is not None:
            t.append(f"DiSPaT: chỉ {100 * fake:.1f}% hàng giả có gradient, nên thay đổi của DiSPaT ở đây chủ yếu đến từ học hàng thật với trọng số khác, không phải từ phủ định hàng giả." if fake < 0.05
                     else f"DiSPaT: {100 * fake:.0f}% hàng giả có gradient, phần phủ định có hoạt động.")
        if gain:
            v = np.mean(list(gain.values()), 0)
            t.append(f"Phân biệt hàng giả với hàng thật (AUC): SFT {v[0]:.1f}, DiSPaT {v[1]:.1f}, AROT {v[2]:.1f}.")
        mv = avg(la, "push_moved")
        if mv is not None:
            t.append(f"AROT chuyển trung bình {100 * mv:.1f}% xác suất mỗi token" + (": quá ít, phương pháp gần như chỉ là học hàng thật." if mv < 0.01 else ".")
                     + (f" Lực đẩy bằng {ga:.2f} lần lực học hàng thật." if ga is not None else ""))
        up = (w - b)[y == 0].mean()
        if up > 0.02 * abs(b[y == 0].mean()):
            t.append(f"NLL hàng thường của AROT TĂNG {up:.2f} so với SFT xuất phát: đẩy quá tay hoặc học thuộc hàng train.")
        notes.append("- " + " ".join(t))
    md.append("### Tóm tắt từng bộ (máy đọc số theo luật cố định)\n\n" + ("\n".join(notes) or "(chưa có bộ nào xong cả hai phương pháp)") + "\n")
    md.append("### Khâu 1. Phần phủ định có lực không?\n\n`|g giả|/|g thật|` của DiSPaT và `|g đẩy|/|g học|` của AROT: lực phủ định so với lực học hàng thật. `đẩy nhầm token thật`: xác suất bị lấy khỏi chính token đúng, càng nhỏ càng tốt.\n")
    table(pd.DataFrame(k1, columns=["Bộ", "seed", "DiSPaT: % giả có gradient", "|g giả|/|g thật|", "cos(giả, thật)", "AROT: phần chuyển", "|g đẩy|/|g học|", "cos(đẩy, học)", "đẩy nhầm token thật"]), "why_1_force", 4)
    md.append("### Khâu 2. Có học được cách nhận ra lỗi của chính model không?\n\nAUC phân biệt hàng do model sinh với hàng thật gốc, cùng một bộ hàng giả của DiSPaT cho cả ba. DiSPaT được train trên chính các hàng giả này nên có lợi thế.\n")
    table(pd.DataFrame(k2, columns=["Bộ", "seed", "vòng sinh", "SFT xuất phát", "DiSPaT", "AROT"]), "why_2_fakes")
    md.append("### Khâu 3. NLL dịch đi đâu?\n\n`nhờ hàng thường`: AUC đổi bao nhiêu nếu chỉ thay điểm của hàng thường, giữ hàng bất thường như SFT; `nhờ hàng bất thường` thì ngược lại. Hai số không nhất thiết cộng lại bằng tổng.\n")
    table(pd.DataFrame(k3, columns=["Bộ", "seed", "Phương pháp", "AUC SFT", "AUC", "tăng: thấp", "tăng: cao", "NLL train", "NLL thường", "NLL bất thường", "nhờ hàng thường", "nhờ hàng bất thường", "giống SFT (hạng hàng thường)"]), "why_3_shift")
    md.append("### Khâu 4. Chênh lệch cuối cùng\n")
    table(pd.DataFrame(k4, columns=["Bộ", "seed", "DiSPaT", "AROT", "AROT − DiSPaT", "thấp", "cao", "giống nhau (mọi hàng)", "giống nhau (bất thường)"]), "why_4_final")
    md.append("### Khâu 5. Cột nào gây ra?\n\nChỉ thay NLL của một cột vào điểm SFT xuất phát rồi xem AUC đổi bao nhiêu. `AROT đẩy` là phần xác suất AROT chuyển ở cột đó.\n")
    t = pd.DataFrame(k5, columns=["Bộ", "seed", "Cột", "AUC riêng cột (SFT)", "DiSPaT đổi cột này", "AROT đổi cột này", "AROT − DiSPaT", "AROT đẩy"])
    table(t.reindex(t["AROT − DiSPaT"].abs().sort_values(ascending=False).index) if len(t) else t, "why_5_columns", 3, show=30)
    md.append("Hàng test hai phương pháp xếp khác nhau nhất, kèm nội dung: `tables/rows_<bộ>_<seed>_arot_w_vs_dispat.csv`. Vết từng token của 24 hàng cố định: `probe_paper/<bộ>/seed*/trace_*.jsonl.gz`.\n")


@section("4. Đường học trong lúc train (hàng train, hàng thường chưa thấy, hàng bất thường)")
def _():
    md.append("Đo trên mẫu nhỏ, 1 hoán vị, chỉ để xem xu hướng. `khoảng cách học thuộc` = NLL hàng thường chưa thấy − NLL hàng train; tăng mạnh là học thuộc. "
              "`tách` = NLL bất thường − NLL thường.\n")
    rows = []
    for (d, s, m, r), log in T.items():
        for x in log:
            if x["kind"] == "quick":
                rows.append([d, s, m, r, x["step"], x["q_nll_train"], x["q_nll_normal"], x["q_nll_anomaly"], x["q_nll_normal"] - x["q_nll_train"],
                             x["q_nll_anomaly"] - x["q_nll_normal"], x["q_auc_nll"], x["q_auc_ot"], x["q_auc_ent"]])
    df = pd.DataFrame(rows, columns=["Bộ", "seed", "Phương pháp", "vòng", "bước", "NLL train", "NLL thường", "NLL bất thường", "khoảng cách học thuộc", "tách", "AUC NLL", "AUC OT", "AUC entropy"])
    df.to_csv(TAB / "learning_curve_full.csv", index=False)
    if len(df):
        g = df.sort_values(["vòng", "bước"]).groupby(["Bộ", "seed", "Phương pháp"], sort=False)
        table(pd.concat([g.head(1).assign(lúc="đầu"), g.tail(1).assign(lúc="cuối")]).sort_values(["Bộ", "seed", "Phương pháp", "lúc"], ascending=[True, True, True, False]), "learning_curve_ends")


@section("5. Học thuộc? NLL trung bình mỗi hàng")
def _():
    rows = []
    for (d, s, m), z in sorted(FIN.items()):
        y = z["y"]
        rows.append([d, s, m, z["train_nll"].mean(), z["nll"][y == 0].mean(), z["nll"][y == 1].mean(), z["nll"][y == 0].mean() - z["train_nll"].mean(),
                     z["nll"][y == 1].mean() - z["nll"][y == 0].mean()])
    table(pd.DataFrame(rows, columns=["Bộ", "seed", "Phương pháp", "train", "thường (test)", "bất thường (test)", "học thuộc", "tách"]), "memorization")


def half(log, key):
    v = [x[key] for x in log if x.get("kind") == "train" and x.get(key) is not None]
    return float(np.mean(v[len(v) // 2:])) if v else None


@section("6. Cơ chế của AROT: OT có thật sự can thiệp không?")
def _():
    md.append("Số đo trung bình ở nửa sau mỗi vòng.\n\n"
              "- `OT can thiệp`: tỉ lệ token mà max trong loss KHÔNG nằm ở token thật. Gần 0 nghĩa là loss đang chỉ là SFT.\n"
              "- `cos với SFT`: góc giữa gradient AROT và gradient SFT trên cùng batch. Gần 1 nghĩa là AROT học y như SFT; `|g| so SFT` nhỏ hơn 1 nghĩa là OT đang phanh.\n"
              "- `giá ở argmax`: chi phí C của token được chọn. Thấp hơn hẳn mức thường gặp (0,5–1) nghĩa là OT chọn token gần nghĩa.\n"
              "- `KL đối thủ`: model đã đi xa đối thủ bao nhiêu trong vòng.\n")
    rows = []
    for (d, s, m, r), log in sorted(T.items()):
        if m.startswith("arot"):
            e = next((x for x in log if x["kind"] == "round"), {})
            a, b = half(log, "g_arot"), half(log, "g_sft")
            rows.append([d, s, m, r, *[half(log, "ot_active" + w) for w in ("", "_frame", "_number", "_text")], half(log, "g_cos"), a / b if a is not None and b else None,
                         half(log, "cost_argmax"), half(log, "kl_opp"), half(log, "p_true_opp"), half(log, "p_true"), e.get("weights_changed"), e.get("rel_change")])
    table(pd.DataFrame(rows, columns=["Bộ", "seed", "Phương pháp", "vòng", "OT can thiệp", "ở khung câu", "ở số", "ở chữ", "cos với SFT", "|g| so SFT", "giá ở argmax",
                                      "KL đối thủ", "p(token thật) đối thủ", "p(token thật) model", "tỉ lệ trọng số đổi", "độ đổi tương đối"]), "arot_mechanism", 4)
    ex = [[d, s, m, r, x["step"], i["column"], i["true"], i["argmax"], i["cost"], *i["p_true"], *i["p_argmax"]]
          for (d, s, m, r), log in sorted(T.items()) for x in log if x["kind"] == "ot_examples" for i in x["items"]]
    pd.DataFrame(ex, columns=["bộ", "seed", "phương pháp", "vòng", "bước", "cột", "token thật", "token argmax", "giá C", "p thật (đối thủ)", "p thật (model)",
                              "p argmax (đối thủ)", "p argmax (model)"]).to_csv(TAB / "arot_examples.csv", index=False)
    md.append("Ví dụ từng token mà OT can thiệp: `tables/arot_examples.csv`\n")


@section("7. Cơ chế của DiSPaT và OT self-play: hàng giả có thật sự dạy model không?")
def _():
    md.append("- `giả có gradient`: tỉ lệ hàng giả vượt qua ngưỡng chặn. Gần 0 nghĩa là hàng giả không dạy gì, phương pháp chỉ là SFT với trọng số khác. OT self-play: hàng giả đã bị đẩy đủ xa thì hết gradient.\n"
              "- `|g giả|/|g thật|`: hàng giả đóng góp bao nhiêu vào hướng cập nhật.\n- `giả trùng thật`: tỉ lệ hàng giả giống hệt hàng thật.\n")
    rows = []
    for (d, s, m, r), log in sorted(T.items()):
        if m in ("dispat", "dispat_paper", "otsp", "otsp_flat"):
            a, b = half(log, "g_fake"), half(log, "g_real")
            first = [x for x in log if x["kind"] == "train"][:1] or [{}]
            rows.append([d, s, m, r, first[0].get("fake_active"), half(log, "fake_active"), half(log, "fake_identical"), a / b if a is not None and b else None, half(log, "g_cos"),
                         half(log, "lr_real"), half(log, "lr_fake"), half(log, "nll_real_opp"), half(log, "nll_real"), half(log, "nll_fake_opp"), half(log, "nll_fake"), half(log, "weight")])
    table(pd.DataFrame(rows, columns=["Bộ", "seed", "Phương pháp", "vòng", "giả có gradient (đầu)", "giả có gradient", "giả trùng thật", "|g giả|/|g thật|", "cos(g thật, g giả)", "log tỉ lệ thật",
                                      "log tỉ lệ giả", "NLL thật, đối thủ", "NLL thật, model", "NLL giả, đối thủ", "NLL giả, model", "trọng số sigmoid"]), "selfplay_mechanism", 4)


@section("7b. OT self-play: OT có tìm đúng chỗ model sinh sai không?")
def _():
    md.append("- `AUC giả/thật`: chi phí OT của ô giả có cao hơn ô thật không. 50 nghĩa là OT không phân biệt được, khi đó trọng số chỉ là nhiễu.\n"
              "- `% hàng w = 0`: hàng giả mà OT coi là giống thật, không bị đẩy.\n- `w của giả trùng thật`: hàng giả giống hệt hàng gốc; nên nhỏ hơn 1.\n")
    rows, cols, ex = [], [], []
    for f in sorted((OUT / "train").glob("*/seed*/otsp_ot*.json")):
        d, s = f.parts[-3], int(f.parts[-2][4:])
        for i in json.loads(f.read_text(encoding="utf-8")):
            c = {k: v for k, v in i["columns"].items() if v["auc_fake_vs_real"] is not None}
            n = [v["n"] for v in c.values()]
            rows.append([d, s, i["iteration"], i["generated_at"], i["pairs"], float(np.average([v["auc_fake_vs_real"] for v in c.values()], weights=n)) if c else None,
                         100 * i["zero_weight"], i["max_weight"], 100 * i["identical"], i["weight_identical"]])
            cols += [[d, s, i["iteration"], i["generated_at"], k, v["n"], v["cost_real"], v["cost_fake"], v["auc_fake_vs_real"], v["error"]] for k, v in i["columns"].items()]
            ex += [[d, s, i["iteration"], w, e["w"], k, *v] for w in ("most_wrong", "least_wrong") for e in i[w][:5] for k, v in e["cells"].items()]
    table(pd.DataFrame(rows, columns=["Bộ", "seed", "vòng train", "vòng sinh", "số cặp", "AUC giả/thật", "% hàng w = 0", "w lớn nhất", "% giả trùng thật", "w của giả trùng thật"]), "otsp_weights")
    pd.DataFrame(cols, columns=["bộ", "seed", "vòng train", "vòng sinh", "cột", "số ô", "chi phí ô thật", "chi phí ô giả", "AUC giả/thật", "mức sai TB"]).to_csv(TAB / "otsp_columns.csv", index=False)
    pd.DataFrame(ex, columns=["bộ", "seed", "vòng", "nhóm", "w", "cột", "thật", "giả"]).to_csv(TAB / "otsp_examples.csv", index=False)
    md.append("Từng cột: `tables/otsp_columns.csv`. Ví dụ hàng OT cho là sai nhất và ít sai nhất: `tables/otsp_examples.csv`\n")


@section("8. Hàng giả của DiSPaT nhìn từ mọi model")
def _():
    md.append("`AUC giả/thật` là NLL có phân biệt được hàng giả với chính hàng thật gốc không (50 = không). So SFT với DiSPaT để biết self-play có dạy được điều này, "
              "và xem nó có đi kèm với tăng AUC trên bất thường thật ở mục 1 không. `giả so với bất thường` là NLL trung bình của hàng giả trừ của bất thường thật "
              "(âm: hàng giả dễ hơn bất thường thật).\n")
    rows, cs = [], []
    for f in sorted(OUT.glob("probe*/*/seed*/fakes_scores.npz")):
        d, s, z = f.parts[-3], int(f.parts[-2][4:]), np.load(f)
        info = {i["iteration"]: i for i in json.loads((f.parent / "fakes_stats.json").read_text())}
        for key in z.files:
            m, k, w, kind = key.split("|")
            if w == "rejected" and kind == "nll":
                fake, real = z[key], z[f"{m}|{k}|chosen|nll"]
                b = FIN.get((d, s, m))
                an = b["nll"][b["y"] == 1].mean() if b is not None else np.nan
                rows.append([d, s, int(k), m, auc(np.r_[np.zeros(len(real)), np.ones(len(fake))].astype(int), np.r_[real, fake]), 100 * float(np.mean(fake > real)),
                             float((fake - real).mean()), float(fake.mean() - an), 100 * info[int(k)]["identical_rows"]])
        cs += [[d, s, k, c, v["n"], 100 * v["same_as_real"], 100 * v["value_seen_in_train"]] for k, i in info.items() for c, v in i["columns"].items()]
    table(pd.DataFrame(rows, columns=["Bộ", "seed", "vòng sinh", "model chấm", "AUC giả/thật", "% giả có NLL cao hơn", "NLL giả − thật", "giả so với bất thường", "% hàng giả trùng thật"]), "fakes_by_model")
    pd.DataFrame(cs, columns=["bộ", "seed", "vòng", "cột", "số lần sinh", "% trùng giá trị thật", "% giá trị có trong train"]).to_csv(TAB / "fakes_by_column.csv", index=False)
    md.append("Theo từng cột: `tables/fakes_by_column.csv`. Ví dụ [thật, giả]: `probe/*/seed*/fakes_iter*.jsonl`\n")


@section("9. Hướng cập nhật trọng số so với SFT ban đầu")
def _():
    md.append("`cos với sft_cont` gần 1: phương pháp đi cùng hướng với SFT train tiếp, tức gần như không thêm thông tin. `% trọng số đổi` thấp là do trọng số lưu bf16 làm tròn mất cập nhật nhỏ.\n")
    rows = []
    for f in sorted(OUT.glob("probe*/*/seed*/geometry.json")):
        g = json.loads(f.read_text())
        n, c = g["names"], np.array(g["cos"])
        for i, m in enumerate(n):
            rows.append([f.parts[-3], int(f.parts[-2][4:]), m, g["rel_norm"][i], 100 * g["changed"][i], *[c[i, n.index(q)] if q in n else None for q in ("sft_cont", "dispat", "arot", "dispat_paper")]])
    table(pd.DataFrame(rows, columns=["Bộ", "seed", "model", "độ đổi tương đối", "% trọng số đổi", "cos với sft_cont", "cos với dispat", "cos với arot", "cos với dispat_paper"]), "weight_geometry", 4)
    md.append("Theo từng lớp và mọi cặp: `probe/*/seed*/geometry.json`\n")


@section("10. Các phương pháp có xếp hạng hàng test giống nhau không?")
def _():
    md.append("Tương quan hạng Spearman của điểm NLL. Gần 1 nghĩa là hai phương pháp gần như là một bộ phát hiện.\n")
    rows = []
    for d, s in RUNS:
        for p, q in (("sft", "sft_cont"), ("sft_cont", "dispat"), ("sft_cont", "arot"), ("sft_cont", "otsp"), ("dispat", "arot"), ("dispat", "otsp"), ("dispat_paper", "arot_w"), ("arot", "otsp"), ("arot", "arot_flat"), ("otsp", "otsp_flat"), ("raw", "sft"), ("raw", "arot")):
            if (d, s, p) in FIN and (d, s, q) in FIN:
                y, a, b = FIN[d, s, p]["y"], FIN[d, s, p]["nll"], FIN[d, s, q]["nll"]
                rows.append([d, s, f"{p} ~ {q}", *[float(spearmanr(a[i], b[i])[0]) for i in (y >= 0, y == 0, y == 1)]])
    table(pd.DataFrame(rows, columns=["Bộ", "seed", "Cặp", "mọi hàng", "hàng thường", "hàng bất thường"]), "score_correlation", 3)


@section("11. Cột nào phát hiện được bất thường, và mỗi phương pháp đổi cột nào?")
def _():
    rows = []
    for (d, s, m), z in sorted(FIN.items()):
        if "col_nll" in z:
            y = z["y"].astype(int)
            for j, c in enumerate(z["columns"]):
                v = {k: np.nan_to_num(z["col_" + k][:, j].astype(float)) for k in ("nll", "ot", "ent", "otv")}
                rows.append([d, s, m, str(c), auc(y, v["nll"]), auc(y, v["ot"]), auc(y, v["otv"]), auc(y, v["ent"]), auc(y, v["nll"] - v["ent"]), z["train_col_nll"][j], v["nll"][y == 0].mean(), v["nll"][y == 1].mean()])
    df = pd.DataFrame(rows, columns=["Bộ", "seed", "Phương pháp", "Cột", "AUC NLL", "AUC OT", "AUC OT-số", "AUC entropy", "AUC (NLL − entropy)", "NLL train", "NLL thường", "NLL bất thường"])
    df.to_csv(TAB / "columns_full.csv", index=False)
    if len(df):
        w = df[df.seed == df.seed.min()].pivot_table(index=["Bộ", "Cột"], columns="Phương pháp", values="AUC NLL")
        w = w[[m for m in ORDER if m in w]].reset_index()
        for m in ("dispat", "arot", "otsp"):
            if m in w and "sft_cont" in w:
                w[f"{m} − sft_cont"] = w[m] - w["sft_cont"]
        key = [c for c in w if str(c).endswith("− sft_cont")]
        if key:
            w = w.reindex(w[key].abs().max(axis=1).sort_values(ascending=False).index)
        md.append("AUC của riêng từng cột (seed đầu), xếp theo mức thay đổi lớn nhất so với SFT train tiếp:\n")
        table(w, "columns_auc", 1, show=40)


@section("12. Từ SFT ban đầu, NLL của hàng thường và bất thường dịch đi đâu?")
def _():
    md.append("Mỗi hàng: NLL sau − NLL của SFT ban đầu. Phương pháp tốt phải giảm ở hàng thường chưa thấy nhiều hơn ở hàng bất thường. `AUC tỉ lệ` chấm bằng log p(gốc) − log p(model): bớt định kiến có sẵn của SmolLM.\n")
    rows = []
    for d, s in RUNS:
        b, raw = FIN.get((d, s, "sft")), RAW.get(d)
        for m in ORDER[1:]:
            z = FIN.get((d, s, m))
            if z is not None and b is not None:
                y, dl = z["y"].astype(int), z["nll"] - b["nll"]
                rows.append([d, s, m, float((z["train_nll"] - b["train_nll"]).mean()), dl[y == 0].mean(), dl[y == 1].mean(), dl[y == 1].mean() - dl[y == 0].mean(),
                             auc(y, sc(z, "nll")), auc(y, z["ent"]), auc(y, z["nll"] - raw["nll"]) if raw is not None else None])
    table(pd.DataFrame(rows, columns=["Bộ", "seed", "Phương pháp", "train", "thường", "bất thường", "bất thường − thường", "AUC NLL", "AUC entropy", "AUC tỉ lệ"]), "shift_from_sft")


@section("13. Từng hàng test đổi hạng nhiều nhất")
def _():
    import common as C
    first, n = min([s for _, s in RUNS], default=0), 0
    for d, s in RUNS:
        if s != first or (d, s, "sft_cont") not in FIN:
            continue
        ref = FIN[d, s, "sft_cont"]
        y, pc = ref["y"].astype(int), {m: 100 * rankdata(FIN[d, s, m]["nll"]) / len(ref["y"]) for m in ORDER if (d, s, m) in FIN}
        Xte = C.load_split(d, Path(os.environ["AROT_BASE"]) / "work" / "dataset")[1]
        if len(Xte) != len(y):
            continue
        for m in ("dispat", "arot", "otsp"):
            if m not in pc:
                continue
            g, rows = (pc[m] - pc["sft_cont"]) * np.where(y == 1, 1, -1), []  # dương: phương pháp xếp đúng hơn SFT train tiếp
            for lab, idx in (("tốt lên", np.argsort(-g)[:25]), ("xấu đi", np.argsort(g)[:25])):
                for i in idx:
                    rows.append([lab, int(i), int(y[i]), g[i], *[pc[q][i] for q in pc], " | ".join(f"{c}={str(v)[:150]}" for c, v in Xte.iloc[i].items())[:1500]])
            pd.DataFrame(rows, columns=["thay đổi", "hàng", "bất thường", "điểm phần trăm hạng", *[f"hạng % {q}" for q in pc], "nội dung"]).to_csv(TAB / f"rows_{d}_{m}_vs_sft_cont.csv", index=False, float_format="%.2f")
            n += 1
    md.append(f"{n} file `tables/rows_<bộ>_<phương pháp>_vs_sft_cont.csv`: 25 hàng tốt lên và 25 hàng xấu đi nhiều nhất, kèm nội dung hàng. "
              "Vết từng token của 24 hàng cố định: `probe/<bộ>/seed*/trace_*.jsonl.gz`\n")


@section("14. Thời gian chạy (phút)")
def _():
    f = OUT / "times.tsv"
    if f.exists():
        t = pd.read_csv(f, sep="\t", names=["Bộ", "seed", "bước", "gpu", "giây"], dtype={"gpu": str})
        t["nhóm"] = t["bước"].str.replace(r"\d+$", "", regex=True)
        g = t.groupby(["Bộ", "nhóm"])["giây"].agg(["count", "mean", "sum"]).reset_index()
        g["mean"], g["sum"] = g["mean"] / 60, g["sum"] / 60
        table(g.rename(columns={"count": "số lần", "mean": "trung bình", "sum": "tổng"}), "times", 1)


# điểm từng hàng, bản gọn để tự phân tích sau khi tải về: {bộ|seed|phương pháp|điểm: mảng}
small = {}
for (d, s, m), z in FIN.items():
    small[f"{d}|y"] = z["y"].astype(np.int8)
    for k in ("nll", "ot", "otv", "ent", "ratio"):
        if z.get(k) is not None:
            small[f"{d}|{s}|{m}|{k}"] = z[k].astype(np.float16 if np.abs(z[k]).max() < 6e4 else np.float32)
np.savez_compressed(OUT / "scores_by_row.npz", **small)

head = ["# Báo cáo: SFT train tiếp, DiSPaT, AROT và OT self-play trên các bộ của Table 1 (SmolLM-360M)\n",
        f"Có {len(FIN)} model cuối trên {len(RUNS)} cặp (bộ dữ liệu, seed). Mọi phương pháp xuất phát từ cùng checkpoint SFT và được chấm với cùng thứ tự cột.\n",
        "**Đọc theo thứ tự:** mục 1 và 2 cho biết có hơn không; mục 6, 7, 7b cho biết cơ chế có hoạt động không; mục 9 và 10 cho biết có khác SFT không; mục 11 đến 13 cho biết khoảng trống nằm ở đâu.\n"]
if errors:
    head.append(f"**Mục bị lỗi:** {errors}\n")
(OUT / "REPORT.md").write_text("\n".join(head + md) + "\n", encoding="utf-8")
print("đã viết", OUT / "REPORT.md", "| mục lỗi:", errors)
sys.exit(1 if errors else 0)
