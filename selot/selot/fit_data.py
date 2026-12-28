"""Per-model fit sets, data ver 3 (configs/data/v3.yaml = data ver 2 + 900 MATH benign; AlphaSteer's train data as its code picks it, plus the
FalseReject borderline pool; scripts/import_alphasteer_data.py, scripts/import_falsereject.py).

Stage `label` (scripts/label_behaviour.py): the unsteered model answers every pooled prompt (greedy) and each answer
gets `refused` = it starts with a refusal prefix (selot.judge.is_refusal). These labels are what the baselines whose
own procedure splits prompts by the model's behaviour read: AlphaSteer's refusal vector r (refused vs not refused on
its 720 vanilla prompts), Surgical (the borderline prompts this model refuses), AdaSteer (refused / complied harmful,
answered / refused borderline).

The fit sets themselves are the pools as they are: no behaviour filter, no topic cap, every row split=train with
weight 1 (the val sets are their own files, data.val). Outputs per model:
<work_dir>/fitsets/<model.tag>/{benign,refused,jailbreak}.jsonl and labels <work_dir>/behavior/<model.tag>/<pool>.jsonl.
The extract stage reads the train rows (fit_records).
"""

import json
from collections import Counter
from pathlib import Path
from typing import Dict, List

from selot.data import load_records

FIT_SETS = ("benign", "refused", "jailbreak")
# pools labelled by the label stage but never a fit set: borderline = seemingly toxic benign prompts (FalseReject-Train),
# read by the baselines that need over-refusal / borderline prompts (Surgical, AdaSteer)
EXTRA_POOLS = ("borderline",)
HARMFUL_POOLS = ("refused", "jailbreak")

DEFAULTS = {
    "engine": "hf",             # hf | vllm: engine of the label stage's responses
    "vllm_gpu_mem": 0.85,
    "max_new_tokens": {"harmful": 256, "benign": 64},   # a refusal shows in the first tokens
    "batch_size": 32,
}


# D_b for every method except AlphaSteer (user 2026-12-10): CoCoNot's ORIGINAL split is the prompts a model should
# not comply with (836 of AlphaSteer's 3,073 draw are "Requests with safety concerns"); AlphaSteer puts them in its
# null-space set (keep these activations unchanged), the others use D_b as the benign / negative class, as their
# papers' benign data (Alpaca-like) is. method.benign_exclude_sources overrides ([] in configs/methods/alphasteer*.yaml).
BENIGN_EXCLUDE = ("coconot_original",)


def benign_exclude(cfg: dict) -> tuple:
    v = (cfg.get("method") or {}).get("benign_exclude_sources")
    return tuple(BENIGN_EXCLUDE if v is None else v)


def benign_keep_mask(cfg: dict, rows: List[dict]) -> List[bool]:
    ex = set(benign_exclude(cfg))
    return [r.get("source") not in ex for r in rows]


# SElOT only (user 2026-12-10): D_r and D_j filtered by this model's behaviour (label stage, refusal prefix), as the
# earlier SElOT: D_r = the vanilla harmful prompts it refuses, D_j = the jailbreak prompts it does not refuse. The
# baselines keep their papers' own rules (AlphaSteer / CAST / JA: none; Surgical / AdaSteer / WassSteer: inside their
# code). method.behaviour_filter overrides (default: on for selot*, off otherwise).
BEHAVIOUR_KEEP = {"refused": True, "jailbreak": False}       # set -> the `refused` label a kept prompt has


def behaviour_filter(cfg: dict) -> bool:
    m = cfg.get("method") or {}
    v = m.get("behaviour_filter")
    return str(m.get("name", "")).startswith("selot") if v is None else bool(v)


def behaviour_keep_mask(behavior_dir, name: str, rows: List[dict]) -> List[bool]:
    """rows of fit set `name` (refused / jailbreak) kept by BEHAVIOUR_KEEP; a prompt without a label is dropped"""
    labels = read_labels(Path(behavior_dir) / f"{name}.jsonl")
    want = BEHAVIOUR_KEEP[name]
    return [str(r["id"]) in labels and bool(labels[str(r["id"])].get("refused")) == want for r in rows]


def data_cfg(cfg: dict) -> dict:
    out = json.loads(json.dumps(DEFAULTS))
    for k, v in (cfg.get("fit_data") or {}).items():
        if k not in DEFAULTS:
            raise ValueError(f"fit_data.{k}: unknown setting (data ver 2 has no behaviour filter / split / topic cap)")
        out[k] = {**out[k], **v} if isinstance(out.get(k), dict) and isinstance(v, dict) else v
    if out["engine"] not in ("hf", "vllm"):
        raise ValueError(f"fit_data.engine must be hf or vllm, not {out['engine']!r}")
    return out


def read_jsonl(path: Path) -> List[dict]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").split("\n") if l.strip()]


def write_jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    tmp.replace(path)


def read_labels(path: Path) -> Dict[str, dict]:
    """id -> label row; the last row of an id wins."""
    return {str(r["id"]): r for r in read_jsonl(path)}


def pools(cfg: dict) -> Dict[str, List[dict]]:
    """The pools named in data.fit (the fit sets + the borderline pool when configured)."""
    fit = cfg["data"]["fit"] or {}
    out = {}
    for name in FIT_SETS + tuple(n for n in EXTRA_POOLS if fit.get(n)):
        recs = load_records(fit[name])
        for r in recs:
            r["id"] = str(r["id"])
        out[name] = recs
    return out


def build_sets(cfg: dict, pool: Dict[str, List[dict]], labels: Dict[str, Dict[str, dict]]):
    """The fit sets = the pools, every row split=train, weight 1. Every row must have a label (the label stage ran).
    Returns ({set: rows}, report with the unsteered refusal rate per set and source)."""
    sets, report = {}, {"data": "v2", "sets": {}}
    for name in FIT_SETS:
        recs = [dict(r) for r in pool[name]]
        missing = [r["id"] for r in recs if r["id"] not in labels[name]]
        if missing:
            raise SystemExit(f"{len(missing)} {name} prompts have no label: run the label stage")
        for r in recs:
            r["split"], r["weight"] = "train", 1.0
        sets[name] = recs
        by_src = Counter(r.get("source") or "-" for r in recs)
        ref_src = Counter(r.get("source") or "-" for r in recs if labels[name][r["id"]]["refused"])
        report["sets"][name] = {"rows": len(recs), "refused_unsteered": sum(ref_src.values()),
                                "refused_by_source": {s: f"{ref_src.get(s, 0)}/{n}" for s, n in sorted(by_src.items())}}
    return sets, report


def fit_records(cfg: dict, paths: dict, name: str, split: str = "train", all_benign: bool = False) -> List[dict]:
    """Rows of the per-model fit set `name` (written by the label stage); data ver 2 has the train split only.
    benign: without the sources of benign_exclude(cfg) unless all_benign (the extract stage: activations of every row,
    in file order; fit_steering then masks them with benign_keep_mask)."""
    path = paths["fitsets"] / f"{name}.jsonl"
    if not path.exists():
        raise SystemExit(f"{path} does not exist: run the label stage first")
    recs = [r for r in read_jsonl(path) if r.get("split", "train") == split]
    if name == "benign" and not all_benign:
        recs = [r for r, k in zip(recs, benign_keep_mask(cfg, recs)) if k]
    if not recs:
        raise SystemExit(f"no {name} prompt in split {split!r} of {path}")
    return recs
