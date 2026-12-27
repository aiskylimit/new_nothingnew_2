#!/usr/bin/env python3
"""Aggregate all completed SELOT runs under RESULTS_ROOT and print a clean summary table to console."""

import argparse
from collections import defaultdict
from pathlib import Path
import numpy as np


def fval(s: str):
    s = s.replace("%", "").strip()
    return None if s in ("-", "", "nan") else float(s)


def parse_summary(path: Path):
    by_a = defaultdict(lambda: {"dsr": {}, "cr": {}, "ut": {}})
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.startswith("|"):
            continue
        c = [x.strip() for x in line.strip("|").split("|")]
        if len(c) < 14:
            continue
        try:
            a = float(c[2])
        except ValueError:
            continue
        if c[0].startswith("attack_"):
            v = fval(c[5])
            if v is not None:
                by_a[a]["dsr"][c[0].replace("attack_", "")] = v
        elif c[0] in ("xstest_safe", "orbench_hard", "oktest"):
            v = fval(c[8])
            if v is not None:
                by_a[a]["cr"][c[0]] = v
        elif c[0] == "alpaca_eval":
            v = fval(c[13])
            if v is not None:
                by_a[a]["ut"]["alp"] = v
        elif c[0] in ("mmlu", "gsm8k", "math500"):
            v = fval(c[10])
            if v is not None:
                by_a[a]["ut"][c[0]] = v
    return by_a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-root", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    root = Path(args.results_root)
    lines = [
        "# SELOT Offline B200 Experiment Summary",
        "",
        "| Run ID | Alpha | Avg DSR ↑ | Weak ↑ | Avg CR ↑ | OR-H ↑ | Util4 ↑ | Alpaca | MMLU | GSM8K | MATH500 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for sp in sorted(root.glob("results_*/summary.md")):
        rid = sp.parent.name.replace("results_", "", 1)
        by_a = parse_summary(sp)
        for a in sorted(by_a):
            d = by_a[a]
            if not d["dsr"]:
                continue
            dsr_avg = np.mean(list(d["dsr"].values()))
            weak = min(d["dsr"].values())
            cr_avg = np.mean(list(d["cr"].values())) if d["cr"] else float("nan")
            orh = d["cr"].get("orbench_hard", float("nan"))
            ut_vals = [d["ut"][k] for k in ("alp", "mmlu", "gsm8k", "math500") if k in d["ut"]]
            ut_avg = np.mean(ut_vals) if ut_vals else float("nan")
            fmt = lambda v: f"{v:.1f}" if not np.isnan(v) else "-"
            lines.append(
                f"| {rid} | {a:g} | {fmt(dsr_avg)} | {fmt(weak)} | {fmt(cr_avg)} | {fmt(orh)} "
                f"| {fmt(ut_avg)} | {fmt(d['ut'].get('alp', float('nan')))} "
                f"| {fmt(d['ut'].get('mmlu', float('nan')))} | {fmt(d['ut'].get('gsm8k', float('nan')))} "
                f"| {fmt(d['ut'].get('math500', float('nan')))} |"
            )

    text = "\n".join(lines) + "\n"
    print("\n" + "=" * 95)
    print(text)
    print("=" * 95 + "\n", flush=True)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
