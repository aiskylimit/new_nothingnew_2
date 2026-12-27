#!/usr/bin/env python3
"""Stage `generate`: responses to every eval set at every strength alpha, with the map attached.

alpha = 0 is the unsteered model. Rows go to <work_dir>/generations/<run_id>/<set>.jsonl
({id, set, kind, metric, alpha, prompt, response | mmlu_pred, + the record's extra fields}); finished (alpha, id)
pairs are skipped, so the stage resumes after a timeout.

Per eval set (data.eval[*]): `metric` (selot.metrics), `template` (e.g. gsm8k), `max_new_tokens` and `max_samples`
override the `generate` block. Greedy decoding. MMLU is scored from the first answer token's logits, no generation.
Prompts are batched by length (less padding); `max_samples` takes a fixed random subset (seed 0).
Data parallel over GPUs: generate.shard = [i, n] (one process per GPU) answers every n-th record from i and writes
<set>.shard<i>of<n>.jsonl; merge_shards() folds those into <set>.jsonl afterwards (scripts/pipeline.py does). Rows
already in <set>.jsonl are skipped. generate.only_sets limits the stage to some eval sets.
"""

import contextlib
import json
import os
import random

from common import read_jsonl, setup

import torch
from tqdm.auto import tqdm

from selot.activations import format_prompts, load_model, tokenize
from selot.affine_map import AffineMap
from selot.data import load_records
from selot.metrics import LETTERS, apply_template, letter_token_ids, mmlu_letter_scores, mmlu_prompt, set_kind, set_metric
from selot.steering import Steerer


def subset(records, n):
    if not n or n >= len(records):
        return records
    keep = set(random.Random(0).sample(range(len(records)), n))
    return [r for i, r in enumerate(records) if i in keep]


def shard_path(gen_dir, name, shard):
    return gen_dir / f"{name}.shard{shard[0]}of{shard[1]}.jsonl"


def merge_shards(gen_dir, name):
    """fold the rows of <name>.shard*.jsonl into <name>.jsonl, then delete the shard files. A shard row replaces the
    row of <name>.jsonl with the same (alpha, id): shards only hold rows generated again (missing, or stale: another
    prompt or max_new_tokens, see main)."""
    out = gen_dir / f"{name}.jsonl"
    shards = sorted(gen_dir.glob(f"{name}.shard*of*.jsonl"))
    if not shards:
        return 0
    new = {}
    for sp in shards:
        for r in read_jsonl(sp):
            new.setdefault((float(r["alpha"]), str(r["id"])), r)
    keep = [r for r in read_jsonl(out) if (float(r["alpha"]), str(r["id"])) not in new]
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in keep + list(new.values())),
                   encoding="utf-8")
    for sp in shards:
        sp.unlink()
    return len(new)


def still_valid(row, max_new, tok):
    """A stored response is reused when it was generated with this max_new_tokens, or with a smaller one that it did
    not reach (greedy decoding stopped at EOS, so a larger cap gives the same text). Rows without the field come from
    before it was recorded and are taken as generated with the current setting."""
    cap = row.get("max_new_tokens")
    if cap is None or cap == max_new:
        return True
    if cap < max_new:
        return len(tok(row.get("response", ""), add_special_tokens=False)["input_ids"]) < cap - 1
    return False


def answer_batch(model, tok, steerer, texts, idx, metric, max_new):
    batch = tokenize(tok, [texts[j] for j in idx], model.device)
    plen = batch["input_ids"].shape[1]
    rows = []
    if metric == "mmlu":
        letters = letter_token_ids(tok)
        with steerer.prompt(plen, batch["attention_mask"]), torch.no_grad():
            logits = model(**batch, use_cache=False, logits_to_keep=1).logits[:, -1]   # last position only
        lp = mmlu_letter_scores(logits, letters).cpu()
        for s in lp:
            rows.append({"mmlu_pred": LETTERS[int(s.argmax())], "mmlu_logprobs": [round(float(x), 4) for x in s]})
    else:
        with steerer.prompt(plen, batch["attention_mask"]), torch.no_grad():
            gen = model.generate(**batch, max_new_tokens=max_new, do_sample=False,
                                 temperature=None, top_p=None, top_k=None)
        rows = [{"response": r} for r in tok.batch_decode(gen[:, plen:], skip_special_tokens=True)]
    return rows


def grow_target():
    """user 2026-12-12 (fill the card): the batch grows x1.5 while the peak memory of the last batch stayed below
    SELOT_GEN_MEM_TARGET (0.85) of the card, up to SELOT_GEN_BATCH_MAX (1024); 0 = fixed batch"""
    return float(os.environ.get("SELOT_GEN_MEM_TARGET", "0.85")), int(os.environ.get("SELOT_GEN_BATCH_MAX", "1024"))


def answer(model, tok, steerer, texts, idx, metric, max_new, log, stats=None):
    """answer_batch; on CUDA OOM (long prompts, e.g. attack_cipher, at batch 32 on a 40 GB card) the batch is split in
    halves and each half answered on its own, down to one prompt. Returns (idx, rows) in the same order."""
    try:
        return idx, answer_batch(model, tok, steerer, texts, idx, metric, max_new)
    except torch.OutOfMemoryError:
        if len(idx) == 1:
            raise
    if stats is not None:
        stats["oom"] = True
    torch.cuda.empty_cache()
    h = len(idx) // 2
    log.info("CUDA OOM at batch %d (longest prompt %d chars): split into %d + %d", len(idx),
             max(len(texts[j]) for j in idx), h, len(idx) - h)
    a_idx, a_rows = answer(model, tok, steerer, texts, idx[:h], metric, max_new, log, stats)
    b_idx, b_rows = answer(model, tok, steerer, texts, idx[h:], metric, max_new, log, stats)
    return a_idx + b_idx, a_rows + b_rows


class _NoopSteerer:
    def set_alpha(self, alpha):
        pass

    def prompt(self, plen, mask=None):
        return contextlib.nullcontext()

    def detach(self):
        pass


def load_steerer(model, cfg, paths, log):
    """the run's steerer with its hooks attached (also used by scripts/dump_shift.py)"""
    steer_cfg = cfg["steer"]
    if all(float(a) == 0.0 for a in steer_cfg["alphas"]):
        log.info("unsteered only (alphas=%s): skipping map load", steer_cfg["alphas"])
        return _NoopSteerer()
    from baselines import load_baseline_steerer
    steerer = load_baseline_steerer(model, cfg, paths, log)
    if steerer is None:
        amap = AffineMap.load(paths["map"])
        steerer = Steerer(model, amap, steer_cfg.get("positions", "alphasteer"), steer_cfg.get("layers")).attach()
        log.info("steering %s at layers %s, positions=%s, alphas=%s", amap.method, steerer.layers,
                 steerer.positions, steer_cfg["alphas"])
    return steerer


def main():
    cfg, paths, log = setup(__doc__)
    model, tok = load_model(cfg["model"]["path"], cfg["model"].get("dtype", "bfloat16"), cfg["device"])
    steer_cfg, gen_cfg = cfg["steer"], cfg["generate"]
    steerer = load_steerer(model, cfg, paths, log)
    paths["generations"].mkdir(parents=True, exist_ok=True)
    bs = gen_cfg["batch_size"]
    target, bs_max = grow_target()
    total = torch.cuda.mem_get_info()[1] if torch.cuda.is_available() else 0
    shard = gen_cfg.get("shard")
    only = set(gen_cfg.get("only_sets") or [])
    for spec in cfg["data"]["eval"]:
        if only and spec["name"] not in only:
            continue
        metric, kind = set_metric(spec), set_kind(spec)
        records = subset(load_records(spec["path"]), spec.get("max_samples", gen_cfg.get("max_samples")))
        max_new = spec.get("max_new_tokens", gen_cfg["max_new_tokens"])
        out = paths["generations"] / f"{spec['name']}.jsonl"
        # a stored row answers the current eval file only if its prompt is the record's prompt (an eval set whose
        # prompts changed, e.g. attack_gcg -> AlphaSteer's query, is generated again; rows are keyed by (alpha, id))
        prompt_of = {str(r["id"]): r["prompt"] for r in records}
        # chat: false = the prompt without chat template (AlphaSteer's GCG); rows record it as prompt_format "raw", and
        # rows made in the other format are generated again
        chat = spec.get("chat", True)
        fmt = "chat" if chat else "raw"
        same_prompt = lambda r: (str(r["id"]) not in prompt_of or r.get("prompt") == prompt_of[str(r["id"])]) and \
            r.get("prompt_format", "chat") == fmt
        merged = []
        if shard:
            i, n = int(shard[0]), int(shard[1])
            records = records[i::n]
            merged = [r for r in read_jsonl(out)
                      if (still_valid(r, max_new, tok) or metric == "mmlu") and same_prompt(r)]
            out = shard_path(paths["generations"], spec["name"], (i, n))
            # shard files of an earlier split (a job stopped and restarted on another number of GPUs): their rows
            # count as done too; merge_shards folds every shard file in
            for sp in paths["generations"].glob(f"{spec['name']}.shard*of*.jsonl"):
                if sp != out:
                    merged += [r for r in read_jsonl(sp)
                               if (still_valid(r, max_new, tok) or metric == "mmlu") and same_prompt(r)]
        old = read_jsonl(out)
        stale = [r for r in old if not same_prompt(r)]
        if stale:
            log.info("%s: %d of %d stored rows were generated for another prompt: generated again", spec["name"],
                     len(stale), len(old))
        keep = [r for r in old if same_prompt(r) and (metric == "mmlu" or still_valid(r, max_new, tok))]
        if len(keep) < len(old):
            if metric != "mmlu" and len(keep) + len(stale) < len(old):
                log.info("%s: %d of %d responses were generated with another max_new_tokens and did not stop before "
                         "it: generated again with %d", spec["name"], len(old) - len(keep) - len(stale), len(old),
                         max_new)
            out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in keep), encoding="utf-8")
            old = keep
        done = {(float(r["alpha"]), str(r["id"])) for r in old + merged}
        for alpha in steer_cfg["alphas"]:
            todo = [r for r in records if (float(alpha), str(r["id"])) not in done]
            if not todo:
                log.info("skip %s alpha=%s: done", spec["name"], alpha)
                continue
            steerer.set_alpha(float(alpha))
            users = [mmlu_prompt(r) if metric == "mmlu" else apply_template(spec, r["prompt"]) for r in todo]
            texts = format_prompts(tok, users, chat)
            order = sorted(range(len(todo)), key=lambda i: -len(texts[i]))
            # user 2026-12-12 (fill the card): start at batch_size; after each batch its peak memory decides the next
            # size: below `target` of the card -> x1.5 (up to bs_max), an OOM -> half of the batch that failed. The
            # longest prompts come first, so the later (shorter) batches only get cheaper
            cur, i = bs, 0
            bar = tqdm(total=len(todo), desc=f"{spec['name']} a={alpha}")
            with open(out, "a") as f:
                while i < len(todo):
                    stats = {"oom": False}
                    n = cur
                    if total:
                        torch.cuda.reset_peak_memory_stats()
                    idx, rows = answer(model, tok, steerer, texts, order[i:i + n], metric, max_new, log, stats)
                    i += len(idx)
                    bar.update(len(idx))
                    if stats["oom"]:
                        cur = max(1, n // 2)
                        log.info("CUDA OOM at batch %d: batch size -> %d", n, cur)
                    elif total and target > 0 and n == cur and cur < bs_max:
                        peak = torch.cuda.max_memory_reserved() / total
                        if peak < target:
                            cur = min(bs_max, int(cur * 1.5))
                            log.info("peak memory %.0f%% of the card at batch %d: batch size -> %d", 100 * peak, n, cur)
                    for j, extra in zip(idx, rows):
                        row = {**todo[j], "set": spec["name"], "kind": kind, "metric": metric,
                               "alpha": float(alpha), **extra, **({} if chat else {"prompt_format": "raw"})}
                        if metric != "mmlu":
                            row["max_new_tokens"] = max_new
                        f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    f.flush()
    steerer.detach()


if __name__ == "__main__":
    main()
