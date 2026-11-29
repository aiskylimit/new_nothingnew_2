"""One markdown report of every rebuttal result on disk (phase 1 + 2), small enough for one fetch job.

Reads only result files (summary.json, run_check.json, analysis tables); changes nothing, safe while
runs are going. Writes _fetch/sgl-report/report.md and prints it.
    python phase2_report.py [--out _fetch/sgl-report/report.md]
"""

import argparse
import datetime
import json
import subprocess
from pathlib import Path

BENCHMARKS = ["aime24", "aime25", "math500", "amc12"]
# eval dir -> (run number, description); anything else that has a summary.json is listed after these
KNOWN = {
    "rebuttal/results/iwc-gain-l05-r1-qwen-1.5b-s1k": ("1", "1.5B ALERD, s1K-1.1"),
    "rebuttal/results/sft-nll-r1-qwen-1.5b-s1k": ("2", "1.5B SFT, s1K-1.1 (dropped)"),
    "rebuttal/results/zeroshot-r1-qwen-1.5b-s1k": ("3", "1.5B zero-shot (dropped)"),
    "rebuttal/results/iwc-gain-l05-lora-qwen25-7b-s1k": ("4", "Qwen2.5-7B ALERD LoRA, s1K-1.1"),
    "rebuttal/results/iwc-gain-l05-b8-lora-qwen25-7b-s1k": ("4-b8", "Qwen2.5-7B ALERD LoRA, eff. batch 8"),
    "rebuttal/results/iwc-gain-l05-lora-qwen3-8b-s1k": ("7", "Qwen3-8B ALERD LoRA, s1K-1.1"),
    "rebuttal/results/iwc-gain-l05-b8-lora-qwen3-8b-s1k": ("7-b8", "Qwen3-8B ALERD LoRA, eff. batch 8"),
    "rebuttal/results/ansstep-mention-r1-qwen-1.5b-s1k": ("10", "1.5B answer-steps, s1K-1.1"),
    "rebuttal/results/sft-asft-r1-qwen-1.5b-palign": ("13", "ASFT, 966 traces"),
    "rebuttal/results/sft-vcore-r1-qwen-1.5b-palign": ("14", "VCORE, 966 traces"),
    "results/positional/runs/r6": ("15", "positional R6"),
    "results/w4/runs/r1q1.5b__alg__P1__S0__tau1_lam0.5_c2__seed42": ("18", "W4 ALERD P1/S0"),
    "results/w4/runs/r1q1.5b__alg__P0__S1__tau1_lam0.5_c2__seed42": ("20", "W4 ALERD P0/S1"),
    "results/hard/runs/r1q1.5b__h59__P0__S0__seed42": ("30", "ALG-hard h59"),
}
# rebuttal/tune/: the run-1 tau/lambda sweep (project_commands_tune_run1.sh)
SUMMARY_GLOBS = ["rebuttal/results/*/summary.json", "rebuttal/tune/results/*/summary.json",
                 "results/*/runs/*/summary.json"]
TABLES = [  # analysis outputs copied in as they are
    "rebuttal/results/comparison-table.md",
    "results/w4/analysis/table_r_w4a.md",
    "results/w4/analysis/table_r_w4b.md",
    "results/hard/analysis/table_r_h1.md",
]
JSONS = [  # small analysis json, shown in a code block
    "results/positional/analysis/a2_summary.json",
    "results/positional/decision.json",
    "results/hard/selection/alg-h59/manifest.json",
]
MAX_JSON_CHARS = 6000


def pct(value):
    return "-" if value is None else f"{100 * value:.2f}"


def mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def aligned(rows: list[list[str]]) -> list[str]:
    """Markdown table with padded columns, so it also reads as a plain table in a job log."""
    widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]
    fmt = lambda row: "| " + " | ".join(c.ljust(w) for c, w in zip(row, widths)) + " |"  # noqa: E731
    return [fmt(rows[0]), "|" + "|".join("-" * (w + 2) for w in widths) + "|", *map(fmt, rows[1:])]


def run_order(d: str):
    run = KNOWN.get(d, ("",))[0]
    number = run.split("-")[0]
    return (d not in KNOWN, int(number) if number.isdigit() else 0, run, d)


def load_runs(root: Path, only: list[str] | None = None) -> list[tuple[str, str, str, dict | str]]:
    """(run, description, eval dir, {benchmark: row} or an error text) for every summary.json on disk;
    with `only`, just the eval dirs whose name contains one of those strings."""
    dirs = sorted({p.parent.relative_to(root).as_posix() for g in SUMMARY_GLOBS for p in root.glob(g)}, key=run_order)
    if only:
        dirs = [d for d in dirs if any(part in d.split("/")[-1] for part in only)]
    runs = []
    for d in dirs:
        run, desc = KNOWN.get(d, ("", d.split("/")[-1] + (" (tune)" if "/tune/" in d else "")))
        try:
            rows = {r["benchmark"]: r for r in json.loads((root / d / "summary.json").read_text())}
        except Exception as error:  # noqa: BLE001 - a half-written file must not stop the report
            rows = f"unreadable summary.json ({error})"
        runs.append((run, desc, d, rows))
    return runs


def check_of(root: Path, d: str) -> str:
    path = root / d / "run_check.json"
    if not path.is_file():
        return "-"
    try:
        return "OK" if json.loads(path.read_text()).get("all_ok") else "NOT OK"
    except Exception:  # noqa: BLE001
        return "?"


def run_table(root: Path, with_dirs: bool = True, only: list[str] | None = None) -> list[str]:
    """Two tables, pass@1 and pass@3 per benchmark (in %), one row per run that has scores."""
    runs = load_runs(root, only)
    if not runs:
        return [f"_no summary.json yet{' for ' + ', '.join(only) if only else ''}_"]
    out = []
    for metric in ("pass@1", "pass@3"):
        k = metric[-1]
        head = ["Run", "Description", *BENCHMARKS, f"Avg p@{k}"]
        if metric == "pass@1":
            head += ["Len", "Check"]
        if with_dirs:
            head.append("Eval dir")
        rows = [head]
        for run, desc, d, scores in runs:
            if isinstance(scores, str):
                rows.append([run or "?", f"{desc}: {scores[:60]}", *["-"] * (len(head) - 2)])
                if with_dirs:
                    rows[-1][-1] = d
                continue
            values = [scores[b].get(metric, scores[b].get("accuracy") if metric == "pass@1" else None)
                      if b in scores else None for b in BENCHMARKS]
            extra = sorted(set(scores) - set(BENCHMARKS))
            row = [run, desc + (f" (+{', '.join(extra)})" if extra else ""), *map(pct, values), pct(mean(values))]
            if metric == "pass@1":
                length = mean([r.get("length", r.get("avg_length", r.get("mean_length"))) for r in scores.values()])
                row += ["-" if length is None else f"{length:.0f}", check_of(root, d)]
            if with_dirs:
                row.append(d)
            rows.append(row)
        out += [f"### {metric} (%)", "", *aligned(rows), ""]
    out.append("Avg = mean over the benchmarks present. Len = mean generation length if the summary has it. "
               "Check = run_check.json (W4 / hard runs).")
    return out


def answer_steps_table(root: Path) -> list[str]:
    """Answer-step statistics (sgl.diagnostics.answer_steps, stage answer_stats) of every track, in %:
    how many steps / tokens contain the final answer, and how much of such a step is the answer itself."""
    paths = sorted(root.glob("rebuttal/answer-steps/*/summary.json"))
    if not paths:
        return ["_no rebuttal/answer-steps/*/summary.json yet (stage answer_stats)_"]
    head = ["Track", "Def", "Samples", "Answer steps", "Step share", "Token share", "Ans tok / step tok",
            "Per step mean", "p10", "median", "p90", "Bare steps", "Weight share", "Enrichment", "Gain share"]
    rows = [head]
    for path in paths:
        track = path.parent.name
        try:
            summary = json.loads(path.read_text())
        except Exception as error:  # noqa: BLE001
            rows.append([track, f"unreadable ({error})"[:60], *["-"] * (len(head) - 2)])
            continue
        for name in ("boxed", "mention"):
            e = summary.get(name) or {}
            dist = e.get("answer_token_ratio_per_answer_step") or {}
            enrich = e.get("weight_enrichment")
            rows.append([track, name, str(summary.get("samples", "-")), str(e.get("answer_steps", "-")),
                         pct(e.get("step_share")), pct(e.get("token_share")),
                         pct(e.get("answer_tokens_within_answer_steps")),
                         *(pct(dist.get(k)) for k in ("mean", "p10", "median", "p90")),
                         pct(e.get("bare_answer_step_share")), pct(e.get("weight_share")),
                         "-" if enrich is None else f"{enrich:.2f}x", pct(e.get("gain_share"))])
    return ["### Answer steps (%)", "", *aligned(rows), "",
            "boxed = step writes the answer in \\boxed{}; mention = answer string anywhere in the step. "
            "Ans tok / step tok = answer-string tokens / all tokens of answer steps (pooled); Per step = the "
            "same ratio per answer step (each step once). Bare = answer steps with < 10 non-answer tokens. "
            "Enrichment = weight share / token share (1.00x = like plain SFT). Details: "
            "rebuttal/answer-steps/<track>/answer-steps.html"]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default="_fetch/sgl-report/report.md")
    parser.add_argument("--table", action="store_true",
                        help="only print the score tables (no file, no analyses), for a job log")
    parser.add_argument("--answer-steps", action="store_true",
                        help="only print the answer-step statistics table (answer tokens / step tokens), for a job log")
    parser.add_argument("--only", default="",
                        help="with --table: comma-separated parts of eval dir names to keep, e.g. b8-lora-qwen25-7b")
    args = parser.parse_args(argv)
    root = Path(__file__).resolve().parent
    if args.answer_steps:
        print(f"== answer-step statistics on disk, {datetime.datetime.now():%Y-%m-%d %H:%M:%S}\n")
        print("\n".join(answer_steps_table(root)))
        return
    if args.table:
        print(f"== scores on disk, {datetime.datetime.now():%Y-%m-%d %H:%M:%S}\n")
        only = [part for part in args.only.split(",") if part]
        print("\n".join(run_table(root, with_dirs=False, only=only or None)))
        found = [d.split("/")[-1] for _, _, d, _ in load_runs(root, only or None)]
        for part in only:
            if not any(part in name for name in found):
                print(f"not scored yet: {part} (no summary.json)")
        return

    out = [f"# SGL rebuttal results\n", f"Generated {datetime.datetime.now():%Y-%m-%d %H:%M:%S} on the server.\n",
           "## Runs\n", *run_table(root), "", "## Answer steps\n", *answer_steps_table(root), ""]

    for rel in TABLES:
        path = root / rel
        out.append(f"## {rel}\n")
        out.append(path.read_text().rstrip() + "\n" if path.is_file() else "_not written yet_\n")

    for rel in JSONS:
        path = root / rel
        out.append(f"## {rel}\n")
        if not path.is_file():
            out.append("_not written yet_\n")
            continue
        text = path.read_text()
        try:
            text = json.dumps(json.loads(text), indent=1)
        except Exception:  # noqa: BLE001
            pass
        if len(text) > MAX_JSON_CHARS:
            text = text[:MAX_JSON_CHARS] + f"\n... ({len(text)} chars, cut)"
        out.append("```json\n" + text + "\n```\n")

    status = subprocess.run(["bash", str(root / "runs_status.sh")], capture_output=True, text=True, timeout=120)
    out.append("## runs_status.sh\n")
    out.append("```\n" + (status.stdout + status.stderr).rstrip() + "\n```\n")

    report = "\n".join(out)
    path = root / args.out
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(report)
    print(report)
    print(f"\n[{path.stat().st_size} bytes -> {path}]")


if __name__ == "__main__":
    main()
