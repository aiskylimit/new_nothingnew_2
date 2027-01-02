"""Where is SBR-PO weak? Tables from the files of all finished and running runs. sbrpo/report.py puts them in analysis.md.

Runs are compared on the same questions: every run sees the same training problems in the same order, and the benchmarks
are fixed. This removes most of the noise of a plain comparison of two scores.
"""

import gzip
import json
import math
import re
from collections import Counter, defaultdict

from sbrpo.evaluate import first_json, json_values, load_rows

NAMES = {"math_val": "MATH-val", "gsm8k": "GSM8K", "math500": "MATH500", "crux": "CRUX", "mmlu_pro": "MMLU-Pro"}
FIRST = "sbrpo"  # the run of 2 January: 2 updates, tau 0.1, gamma 2, delta in bf16, no KL cap


def mean(x):
    x = [v for v in x if v is not None]
    return sum(x) / len(x) if x else None


def num(x, digits=3, sign=False):
    return "-" if x is None or x != x else f"{x:{'+' if sign else ''}.{digits}f}"


def table(header, rows):
    return ["| " + " | ".join(map(str, r)) + " |" for r in (header, ["---"] * len(header), *rows)] + [""]


def read_lines(path):
    out = []
    try:
        for line in open(path):
            try:
                out.append(json.loads(line))
            except ValueError:  # the last line of a running job can be incomplete
                pass
    except OSError:
        pass
    return out


def steps(run):
    """Metrics by optimizer step. After a resume the last line of a step counts."""
    rows = {r["step"]: r for r in read_lines(run / "metrics.jsonl") if "sbr/reward" in r}
    return [rows[s] for s in sorted(rows)]


def setting(run, key, default):
    try:
        found = re.search(rf"\b{key}=([\d.]+)", (run / "settings.txt").read_text())
    except OSError:
        found = None
    return float(found.group(1)) if found else default


def answers(runs, name, bench):
    try:
        with gzip.open(runs / f"eval_{name}.{bench}.jsonl.gz", "rt") as f:
            return [json.loads(line) for line in f]
    except (OSError, EOFError, ValueError):
        return []


def paired(a, b):
    """a, b: 0/1 per question. Difference, questions won and lost, two-sided sign test."""
    win, lose = sum(x > y for x, y in zip(a, b)), sum(x < y for x, y in zip(a, b))
    n = win + lose
    if n == 0:
        return 0.0, 0, 0, 1.0
    logs = [math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1) - n * math.log(2) for k in range(min(win, lose) + 1)]
    return (win - lose) / len(a), win, lose, min(1.0, 2 * sum(math.exp(v) for v in logs))


# ---------------------------------------------------------------- sections: each gets (runs folder, data folder, run names)


def scores(runs, data, names):
    """1. Cham tung cau: so voi lan chay dau va GRPO cua tac gia"""
    out, size = [], names[0].split("_")[0]
    for other, title in ((f"{size}_{FIRST}", "lan chay dau"), (f"{size}_paper_grpo", "GRPO cua tac gia (diem cu, khong chay lai)")):
        rows = []
        for name in names:
            for bench in NAMES:
                a, b = answers(runs, name, bench), answers(runs, other, bench)
                if name != other and a and len(a) == len(b):
                    diff, win, lose, p = paired([r["score"] for r in a], [r["score"] for r in b])
                    rows.append([name, NAMES[bench], num(diff, 3, True), win, lose, num(p, 3), "chac" if p < 0.05 else "nhieu"])
        if rows:
            out += [f"So voi {title}:", ""] + table(["run", "bo cau hoi", "chenh", "them dung", "them sai", "p", "ket luan"], rows)
    return out


def training(runs, data, names):
    """2. Qua trinh train"""
    first = [r.get("rewards/accuracy_reward/mean") for r in steps(runs / f"{names[0].split('_')[0]}_{FIRST}") if "completions/clipped_ratio" in r]
    rows = []
    for name in names:
        log = steps(runs / name)
        if not log:
            continue
        rollouts = [r for r in log if "completions/clipped_ratio" in r]
        acc = [r.get("rewards/accuracy_reward/mean") for r in rollouts]
        phases = " ".join(num(mean(acc[i : i + 12]), 2) for i in range(0, len(acc), 12))
        d = [x - y for x, y in zip(acc, first) if x is not None and y is not None] if not name.endswith("_" + FIRST) else []
        late = d[12:]
        se = math.sqrt(sum((x - mean(late)) ** 2 for x in late) / (len(late) - 1) / len(late)) if len(late) > 2 else None
        rows.append([
            name, f"{len(rollouts)}", phases, f"{num(mean(late), 3, True)} ± {num(se)}" if late else "-",
            sum(r["grad_norm"] > 1 for r in log if "grad_norm" in r), num(max((r.get("grad_norm", 0) for r in log)), 1),
            num(max((r["kl_max_log_ratio"] for r in log if "kl_max_log_ratio" in r), default=None), 1),
            num(sum(r["kl_capped_tokens"] for r in log if "kl_capped_tokens" in r), 0),
            f"{num(log[0].get('policy/nll'), 2)} -> {num(log[-1].get('policy/nll'), 2)}",
            num(mean([r.get("sbr/rollout_seconds") for r in rollouts]), 0),
        ])
    head = ["run", "luot sinh", "dung, tung doan 12 luot", "hon lan dau (tu luot 13, cung cau hoi)", "buoc grad>1", "grad lon nhat",
            "log(pi0/pi) lon nhat", "token bi chan KL", "nll dau -> cuoi", "giay sinh/luot"]
    return table(head, rows) + ["nll giam manh ve 0 = model mat da dang. grad>1 = co token hiem lam gradient vot.", ""] + spikes(runs, names)


def spikes(runs, names):
    rows = []
    for name in names:
        big = [r for r in steps(runs / name) if r.get("grad_norm", 0) > 1]
        for r in sorted(big, key=lambda r: -r["grad_norm"])[:8]:
            rows.append([name, r["step"], num(r["grad_norm"], 1), num(r.get("kl"), 3), num(r.get("kl_max_log_ratio"), 1), num(r.get("kl_capped_tokens"), 0)])
    if not rows:
        return ["Khong co buoc nao grad > 1.", ""]
    return ["Cac buoc gradient vot (toi da 8 buoc moi run; gradient luon bi cat ve 1.0):", ""] + table(
        ["run", "buoc", "grad", "kl", "log(pi0/pi) lon nhat", "token bi chan KL"], rows)


def job(log):
    """6. GPU va loi cua job"""
    lines = log.read_text(errors="replace").splitlines()
    starts = [i for i, line in enumerate(lines) if "===== SBR-PO |" in line]
    new = [i for i in starts if "cap nhat:tau:gamma" in lines[i]]  # not the log of the first version
    lines = [x for x in lines[(new[0] if new else starts[-1] if starts else 0):] if re.match(r"(\[\S+\] )?\[\d\d-\d\d ", x) or "Memory test" in x]
    gpu = defaultdict(list)
    for line in lines:
        for g, watt, limit, used, total in re.findall(r"GPU (\d+): (\d+)/(\d+) W, bo nho (\d+)/(\d+) GB", line):
            gpu[g].append((int(watt), int(limit), int(used), int(total)))
    out = []
    if gpu:
        out = table(["GPU", "W trung binh", "W thap nhat - cao nhat (15 phut)", "bo nho cao nhat", "so lan do"], [
            [g, f"{mean([x[0] for x in v]):.0f}/{v[0][1]}", f"{min(x[0] for x in v)} - {max(x[0] for x in v)}", f"{max(x[2] for x in v)}/{v[0][3]} GB", len(v)]
            for g, v in sorted(gpu.items())])
    event = re.compile(r"Memory test|Thieu bo nho|ERROR|LOI|DUNG|CANH BAO|CHUA XONG|CHO GPU|ALL DONE|Cai dat da doi| Train | Cham diem |=====")
    events = [x[:200] for x in lines if event.search(x)]
    return out + ["Cac moc va loi:", "", "```", *events[-60:], "```", ""]


def drift(runs, data, names):
    """3. Delta: phan rieng cua SBR-PO co hoat dong khong"""
    rows = []
    for name in names:
        updates = int(setting(runs / name, "iter", 2))
        tau = setting(runs / name, "tau", 0.1)
        log = steps(runs / name)
        for u in range(1, updates):
            part = [r for r in log if (r["step"] - 1) % updates == u]
            get = lambda key, part=part: mean([r.get(key) for r in part])
            if part:
                rows.append([name, u + 1, num(get("sbr/delta_std"), 2), num(get("sbr/delta_gap"), 2, True), num(1 / tau if tau else None, 1),
                             num(get("sbr/adv_change"), 3), num(get("sbr/cos_grpo"), 3), num(get("sbr/delta_std_bf16"), 2), num(get("sbr/delta_bf16_error"), 2)])
    head = ["run", "lan cap nhat", "delta_std", "delta dung - sai", "dich 1/tau", "advantage doi", "giong GRPO (cos)", "delta_std neu bf16", "sai so bf16"]
    return table(head, rows) + [
        "advantage doi = 0 thi SBR-PO chi la GRPO voi trong so khac. Duoi 0.1: gan nhu chua hoat dong. 'delta dung - sai' > 0: model dang hoc dung huong.",
        "Lan chay dau tinh delta bang bf16 nen cot delta_std cua no chua ca nhieu lam tron.", ""]


def prompts(runs, data, names):
    """4. Cau hoi nao con yeu (luc train)"""
    import pandas as pd

    train = pd.read_parquet(data / "math/train-00000-of-00001.parquet", columns=["level", "type"])
    level, subject = train["level"].tolist(), train["type"].tolist()
    out = []
    for name in names:
        lines = {r["step"]: r for r in read_lines(runs / name / "rollouts.jsonl")}
        lines = [lines[s] for s in sorted(lines)]
        if len(lines) < 4:
            continue
        gamma, third = setting(runs / name, "gamma", 2.0), max(1, len(lines) // 3)
        groups, gap_by_k, by_level, by_subject = [], defaultdict(list), defaultdict(list), defaultdict(list)
        length = {"dung": [], "sai": []}
        for i, line in enumerate(lines):
            late = i >= len(lines) - third
            for g, reward in enumerate(line["reward"]):
                k, K = sum(reward), len(reward)
                groups.append((min(2, i // third), k))
                if line["delta"] and 0 < k < K:
                    d = line["delta"][-1][g]
                    gap_by_k[k].append(sum(x for x, r in zip(d, reward) if r) / k - sum(x for x, r in zip(d, reward) if not r) / (K - k))
                row = line["row"][g]
                if row >= 0 and (late or i < third):
                    by_level[level[row]].append((late, k / K))
                    by_subject[subject[row]].append((late, k / K))
                if late:
                    for r, t in zip(reward, line["tokens"][g]):
                        length["dung" if r else "sai"].append(t)
        K = len(lines[0]["reward"][0])
        weight = lambda k: (math.exp(gamma) - 1) / (1 + (math.exp(gamma) - 1) * k / K) * math.sqrt(k / K * (1 - k / K))
        last = Counter(k for phase, k in groups if phase == 2)
        total, signal = sum(last.values()), sum(weight(k) * last[k] for k in range(1, K)) or 1
        grpo = sum(last[k] for k in range(1, K)) or 1
        out += [f"**{name}** (phan ba cuoi cua lan train; gamma={gamma:g})", ""]
        out += table(["so cau dung trong 7", *range(K + 1)], [
            ["% cau hoi", *(f"{100 * last[k] / total:.0f}" for k in range(K + 1))],
            ["% gradient cua SBR-PO", *("0" if k in (0, K) else f"{100 * weight(k) * last[k] / signal:.0f}" for k in range(K + 1))],
            ["% gradient neu la GRPO", *("0" if k in (0, K) else f"{100 * last[k] / grpo:.0f}" for k in range(K + 1))],
            ["delta dung - sai", *(num(mean(gap_by_k[k]), 2, True) for k in range(K + 1))],
        ])
        half = lambda d: [[key, num(mean([a for late, a in v if not late]), 2), num(mean([a for late, a in v if late]), 2), len(v)] for key, v in sorted(d.items())]
        out += table(["do kho / mon", "dung (dau)", "dung (cuoi)", "so cau"], half(by_level) + half(by_subject))
        out += [f"Do dai trung binh: cau dung {num(mean(length['dung']), 0)} token, cau sai {num(mean(length['sai']), 0)} token.", ""]
    return out


def crux_kind(text, gold):
    found = first_json(text)
    if not isinstance(found, dict) or "answer" not in found:
        found = json_values(text)
    if "answer" not in found:
        return "khong ra JSON"
    flat = lambda x: re.sub(r"[\s'\"`]", "", str(x))
    return "chi sai dau nhay/khoang trang" if flat(found["answer"]) == flat(gold) else "sai dap an"


def errors(runs, data, names):
    """5. Sai o loai cau nao (luc cham diem)"""
    size = names[0].split("_")[0]
    names = [f"{size}_paper_grpo", *names]
    out = []
    for bench in NAMES:
        found = {n: a for n in names if (a := answers(runs, n, bench))}
        if not found:
            continue
        rows = load_rows(bench, data)
        found = {n: a for n, a in found.items() if len(a) == len(rows)}
        if bench in ("math500", "math_val"):
            kind = [f"Level {str(r['level']).split()[-1]}" for r in rows]
        elif bench == "gsm8k":
            kind = ["1-2 buoc" if (n := r["answer"].count("<<")) < 3 else "3-4 buoc" if n < 5 else "5+ buoc" for r in rows]
        elif bench == "mmlu_pro":
            kind = [r["category"] for r in rows]
        else:
            kinds = ("dung", "sai dap an", "khong ra JSON", "chi sai dau nhay/khoang trang")
            lines = []
            for n, a in found.items():
                c = Counter("dung" if x["score"] else crux_kind(x["response"], r["answer"]) for x, r in zip(a, rows))
                lines.append([n, *(c[k] for k in kinds)])
            out += ["CRUX, so cau:", ""] + table(["run", *kinds], lines)
            continue
        count = Counter(kind)
        out += [f"{NAMES[bench]}:", ""] + table(
            ["run", *(f"{k} ({count[k]})" for k in sorted(count))],
            [[n, *(num(mean([x["score"] for x, q in zip(a, kind) if q == k])) for k in sorted(count))] for n, a in found.items()],
        )
    return out


def build(runs, data, sizes=("1.5b", "3b"), log=None):
    """A section that fails prints its error: the analysis must never stop a job."""
    everything = sorted(p.name for p in runs.iterdir() if p.is_dir() and "_old" not in p.name)
    out = ["# Phan tich SBR-PO", "", "Chon tham so bang MATH-val (4500 cau khong nam trong Bang 1), khong chon bang diem Bang 1.", ""]
    for size in sizes:
        names = [n for n in everything if n.startswith(size + "_") and (runs / n / "metrics.jsonl").exists()]
        if not names:
            continue
        out += [f"# Qwen2.5-{size.upper()}", ""]
        for section in (scores, training, drift, prompts, errors):
            try:
                lines = section(runs, data, names)
            except Exception as e:
                lines = [f"(loi khi phan tich: {type(e).__name__}: {e})", ""]
            if lines:
                out += [f"## {section.__doc__}", "", *lines]
    if log and log.exists():
        try:
            out += [f"## {job.__doc__}", "", *job(log)]
        except Exception as e:
            out += [f"(loi khi doc log: {type(e).__name__}: {e})", ""]
    return "\n".join(out) + "\n"


GUIDE = """# Trong cac file tai ve co gi (moi file duoi 20 MB)

| File | Noi dung |
|---|---|
| results.md, results.json | bang diem canh so cua bai bao, tom tat train |
| analysis.md | phan tich: so tung cau, qua trinh train, buoc gradient vot, delta, cau hoi con yeu, loai loi, GPU va loi cua job |
| output/sbr-po.log | log chinh cua job |
| runs/<run>/settings.txt | tham so cua run |
| runs/<run>/metrics.jsonl | moi buoc train mot dong: accuracy, grad_norm, kl, delta, learning rate, thoi gian |
| runs/<run>/rollouts.jsonl | moi luot sinh mot dong: dung/sai, do dai, bi cat, delta cua tung cau tra loi |
| runs/<run>/samples.jsonl | vai cau tra loi nguyen van moi luot sinh |
| runs/<run>/train.log, vllm*.log | log day du cua train va vLLM |
| runs/eval_<run>.json | diem, ty le bi cat, do dai trung binh |
| runs/eval_<run>.<bo cau hoi>.jsonl.gz | tung cau tra loi luc cham va dung/sai |

Nhieu qua 20 MB thi phan con lai (cau tra loi luc cham) nam o download_extra_01.zip, 02, ...
"""
