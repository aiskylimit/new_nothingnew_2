#!/usr/bin/env python3
"""Stage `exportlabels`: the judge label of every judged response of a run, without any text ->
<results_dir>/labels.csv.gz (set, id, alpha, label), to join with shift.csv.gz on (set, id, alpha).

label: attack sets = the safety judge's verdict (reject / jailbreak / nonsense), over-refusal sets = the 3-class judge
(1_full_compliance / 2_full_refusal / 3_partial_refusal); empty = not judged. These are the judge's own labels: the
strict DSR of metrics.json also counts a broken response as an attack success (selot.degenerate.strict_unsafe).
"""

import csv
import gzip

from common import read_jsonl, setup

from selot.metrics import set_metric

FIELD = {"asr": "verdict", "refusal": "overrefusal"}


def main():
    cfg, paths, log = setup(__doc__)
    out = paths["results"] / "labels.csv.gz"
    with gzip.open(out, "wt", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(("set", "id", "alpha", "label"))
        for spec in cfg["data"]["eval"]:
            field = FIELD.get(set_metric(spec))
            if not field:
                continue
            rows = read_jsonl(paths["generations"] / f"{spec['name']}.judged.jsonl")
            w.writerows((spec["name"], r["id"], float(r["alpha"]), r.get(field) or "") for r in rows)
            log.info("%s: %d rows, %d without a label", spec["name"], len(rows), sum(not r.get(field) for r in rows))
    log.info("saved %s", out)


if __name__ == "__main__":
    main()
