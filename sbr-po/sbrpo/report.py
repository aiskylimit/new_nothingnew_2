"""Prints the results in the layout of Table 1 and packs output/download.zip (always below 20 MB).

    python -m sbrpo.report --base /mnt/local/<project>/sbr-po
"""

import argparse
import json
import os
import zipfile
from pathlib import Path

LIMIT = 19_000_000
COLUMNS = {"gsm8k": "GSM8K", "math500": "MATH500", "crux": "CRUX", "mmlu_pro": "MMLU-Pro"}
PAPER = {  # Table 1. LiveCodeBench and AlpacaEval are not evaluated here.
    "1.5b": {
        "Qwen2.5-1.5B (bai bao)": [0.002, 0.090, 0.000, 0.297],
        "+ GRPO (bai bao)": [0.747, 0.560, 0.328, 0.315],
        "+ INTUITOR (bai bao)": [0.711, 0.530, 0.296, 0.310],
    },
    "3b": {
        "Qwen2.5-3B (bai bao)": [0.673, 0.544, 0.236, 0.377],
        "+ GRPO (bai bao)": [0.826, 0.636, 0.341, 0.403],
        "+ GRPO-PV (bai bao)": [0.820, 0.636, 0.299, 0.398],
        "+ INTUITOR (bai bao)": [0.792, 0.612, 0.416, 0.379],
    },
}


def read_json(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def read_metrics(run):
    """One dict per step. After a resume the last line of a step counts."""
    steps = {}
    try:
        for line in (run / "metrics.jsonl").read_text().splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if "sbr/reward" in row:
                steps[row["step"]] = row
    except OSError:
        pass
    return [steps[s] for s in sorted(steps)]


def mean(x):
    return sum(x) / len(x) if x else None


def num(x, digits=3):
    return "-" if x is None else f"{x:.{digits}f}"


def table(header, rows):
    return ["| " + " | ".join(header) + " |", "|---" * len(header) + "|"] + ["| " + " | ".join(r) + " |" for r in rows]


def build(runs):
    lines, data = ["# SBR-PO, Bang 1 (giai ma greedy)", ""], {}
    names = [n for n in sorted(p.name for p in runs.iterdir() if p.is_dir())]
    for size in PAPER:
        rows = [[name] + [num(v) for v in values] for name, values in PAPER[size].items()]
        for name in [f"{size}_paper_grpo"] + [n for n in names if n.startswith(size + "_")]:
            scores = read_json(runs / f"eval_{name}.json")
            if scores:
                data.setdefault(name, {})["eval"] = scores
                label = "GRPO cua tac gia, minh cham" if name.endswith("_paper_grpo") else name
                rows.append([label] + [num(scores.get(c, {}).get("score")) for c in COLUMNS])
        lines += table([size.upper(), *COLUMNS.values()], rows) + [""]
        own = read_json(runs / f"eval_{size}_paper_grpo.json")
        for c, paper in zip(COLUMNS, PAPER[size]["+ GRPO (bai bao)"]):
            if c in own and abs(own[c]["score"] - paper) > 0.03:
                lines += [f"CANH BAO: {COLUMNS[c]} cua checkpoint tac gia la {num(own[c]['score'])}, bai bao ghi {num(paper)}. Chua nen so voi so cua bai.", ""]

    rows = []
    for name in names:
        log = read_metrics(runs / name)
        if not log:
            continue
        # "completions/clipped_ratio" is logged once per rollout
        rollouts = [r for r in log if "completions/clipped_ratio" in r]
        reward = [r.get("rewards/accuracy_reward/mean") for r in rollouts]
        reward = [r for r in reward if r is not None]
        k = max(1, min(5, len(reward) // 2))
        row = {
            "steps": log[-1]["step"],
            "accuracy_first": mean(reward[:k]),
            "accuracy_last": mean(reward[-k:]),
            "max_delta_std": max(r.get("sbr/delta_std", 0.0) for r in log),
            "truncated_last": mean([r["completions/clipped_ratio"] for r in rollouts[-k:]]),
            "mean_length_last": mean([r.get("completions/mean_length", 0.0) for r in rollouts[-k:]]),
            "settings": (runs / name / "settings.txt").read_text().strip() if (runs / name / "settings.txt").exists() else "",
        }
        data.setdefault(name, {})["train"] = row
        state = "xong" if (runs / name / "done").exists() else "dang chay / dung"
        rows.append([name, state, str(row["steps"]), num(row["accuracy_first"]), num(row["accuracy_last"]), num(row["max_delta_std"], 2), num(row["truncated_last"]), num(row["mean_length_last"], 0)])
    if rows:
        lines += table(["Train", "trang thai", "buoc", "dung (dau)", "dung (cuoi)", "max delta_std", "bi cat", "do dai"], rows)
        lines += ["", "max delta_std: nho hon 10 ro ret la on; quanh hoac tren 10 keo dai thi giam NUM_ITERATIONS."]
        lines += ["SBR-PO cap nhat NUM_ITERATIONS lan moi luot sinh, cac dong cua bai bao cap nhat 1 lan."]
    return "\n".join(lines) + "\n", data


def tail(path, size):
    with open(path, "rb") as f:
        f.seek(max(0, os.path.getsize(path) - size))
        return f.read()


def pack(base, text, data):
    """Most useful files first; a file that would pass the limit is left on the server and listed."""
    runs, out = base / "runs", base / "output"
    tmp = out / f".download.{os.getpid()}.tmp"
    wanted = [(p, 4_000_000) for p in (out / "sbr-po.log",) if p.exists()]
    for pattern in ("*/settings.txt", "*/metrics.jsonl", "*/samples.jsonl", "eval_*.json", "eval_*.log", "*/vllm*.log", "*/train.log"):
        wanted += [(p, 2_000_000) for p in sorted(runs.glob(pattern))]
    for name in COLUMNS:
        wanted += [(p, None) for p in sorted(runs.glob(f"eval_*.{name}.jsonl.gz"))]
    left = []
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("results.md", text)
        z.writestr("results.json", json.dumps(data, indent=1))
        for path, keep in wanted:
            content = tail(path, keep) if keep else path.read_bytes()
            if z.fp.tell() + len(content) + 100_000 > LIMIT:  # size before compression, so never too low
                left.append(str(path))
                continue
            z.writestr(str(path.relative_to(base)), content)
        if left:
            z.writestr("con_tren_server.txt", "\n".join(left) + "\n")
    os.replace(tmp, out / "download.zip")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, required=True)
    args = parser.parse_args()
    text, data = build(args.base / "runs")
    print(text)
    pack(args.base, text, data)
