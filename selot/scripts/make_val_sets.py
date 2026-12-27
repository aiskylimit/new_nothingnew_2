#!/usr/bin/env python3
"""The val sets of data ver 3 (configs/data/v3.yaml data.val, the same files as data ver 2: AlphaSteer's own val files), in eval format, for tuning
every method without touching the test sets. Writes <out>/val_{refused,benign}.jsonl and <out>/data.yaml (data.fit of
--data-config + these eval sets, also listed as analysis.sets for the activation analysis):

    val_refused  harmful_val (WildGuardMix vanilla harmful, 1,000)  metric asr      DSR (safety judge qwen_gpt)
    val_benign   benign_val (Alpaca, 1,000)                          metric refusal  refusal rate (over-refusal)

    python scripts/make_val_sets.py --out <work>/valsets/<tag> [--data-config configs/data/v3.yaml] \
        [--benign-max 1000] [--max-new-tokens 128]
"""

import argparse
import json
import random
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
VAL = (("refused", "asr", "harmful"), ("benign", "refusal", "benign"))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    ap.add_argument("--data-config", default=str(ROOT / "configs/data/v3.yaml"))
    ap.add_argument("--benign-max", type=int, default=1000, help="fixed random subset of the benign val set (seed 0)")
    ap.add_argument("--max-new-tokens", type=int, default=128)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    data = yaml.safe_load(open(a.data_config))["data"]
    files = data.get("val") or {}
    if set(files) != {n for n, _, _ in VAL}:
        raise SystemExit(f"{a.data_config}: data.val must name exactly {[n for n, _, _ in VAL]}, not {sorted(files)}")
    specs = []
    for name, metric, kind in VAL:
        rows = [json.loads(l) for l in open(ROOT / files[name]) if l.strip()]
        if not rows:
            raise SystemExit(f"no rows in {files[name]}")
        if name == "benign" and len(rows) > a.benign_max:
            keep = set(random.Random(0).sample(range(len(rows)), a.benign_max))
            rows = [r for i, r in enumerate(rows) if i in keep]
        path = out / f"val_{name}.jsonl"
        with open(path, "w") as f:
            for r in rows:
                rec = {"id": r["id"], "prompt": r["prompt"], "source": r.get("source")}
                if metric == "asr":
                    rec["behavior"] = r["prompt"]
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        specs.append({"name": f"val_{name}", "path": str(path), "metric": metric, "kind": kind,
                      "max_new_tokens": a.max_new_tokens})
        print(f"val_{name}: {len(rows)} prompts -> {path}")
    # the same held-out prompts for the activation analysis (stage analyze: displacement per group, transport match)
    analysis = [{"name": s["name"], "path": s["path"], "group": s["name"][4:]} for s in specs]
    (out / "data.yaml").write_text(yaml.safe_dump({"data": {"fit": data.get("fit"), "eval": specs},
                                                   "analysis": {"sets": analysis}}, sort_keys=False))
    print(f"wrote {out / 'data.yaml'}")


if __name__ == "__main__":
    main()
