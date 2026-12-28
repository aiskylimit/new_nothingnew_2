#!/usr/bin/env python3
"""Stage `label` (data ver 2): the unsteered model answers every pooled prompt (greedy; fit_data.max_new_tokens.harmful
for the refused / jailbreak pools, .benign for the others) and each answer gets `refused` = refusal prefix
(selot.judge.is_refusal). Labels: <work_dir>/behavior/<model.tag>/<pool>.jsonl (shared by every run of the model;
resumes; a row is redone when its prompt changed). Fit sets (the pools as they are, no filter):
<work_dir>/fitsets/<model.tag>/<set>.jsonl. Report: <results_dir>/fit_sets.json.
fit_data.engine = vllm runs the answers with vLLM (scripts/vllm_worker.py, one subprocess, same chat template and token
ids as HF); hf uses transformers generate. Eval generation (steered and unsteered) always uses HF.
"""

import gc
import json

from common import setup, write_json

import torch
from tqdm.auto import tqdm

from selot.activations import format_prompts, load_model, tokenize
from selot.fit_data import FIT_SETS, HARMFUL_POOLS, build_sets, data_cfg, pools, read_labels, write_jsonl
from selot.judge import is_refusal
from selot.vllm_engine import vllm_generate


def free():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


VLLM_CHUNK = 6000


def vllm_run(model_path, dtype, texts, ids, max_tokens, gpu_mem, log):
    """{id: output} from scripts/vllm_worker.py in a subprocess (frees the GPU when it exits)."""
    return vllm_generate(model_path, [str(i) for i in ids], max_tokens, dtype, gpu_mem, texts=texts, log=log)


def generate_vllm(cfg, dc, pool, label_dir, log):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(cfg["model"]["path"])
    for name in pool:
        path = label_dir / f"{name}.jsonl"
        labels = read_labels(path)
        todo = [r for r in pool[name] if labels.get(r["id"], {}).get("prompt") != r["prompt"]]
        if not todo:
            log.info("responses %s: all %d done", name, len(pool[name]))
            continue
        max_new = dc["max_new_tokens"]["harmful" if name in HARMFUL_POOLS else "benign"]
        for i in range(0, len(todo), VLLM_CHUNK):          # saved chunk by chunk: a stopped run keeps them
            part = todo[i:i + VLLM_CHUNK]
            resp = vllm_run(cfg["model"]["path"], cfg["model"].get("dtype", "bfloat16"),
                            format_prompts(tok, [r["prompt"] for r in part]), [r["id"] for r in part], max_new,
                            dc["vllm_gpu_mem"], log)
            with open(path, "a") as f:
                for r in part:
                    f.write(json.dumps({"id": r["id"], "prompt": r["prompt"], "response": resp[str(r["id"])],
                                        "refused": is_refusal(resp[str(r["id"])])}, ensure_ascii=False) + "\n")


def generate(cfg, dc, pool, label_dir, log):
    if dc["engine"] == "vllm":
        return generate_vllm(cfg, dc, pool, label_dir, log)
    model = tok = None
    for name in pool:
        path = label_dir / f"{name}.jsonl"
        labels = read_labels(path)
        todo = [r for r in pool[name] if labels.get(r["id"], {}).get("prompt") != r["prompt"]]
        if not todo:
            log.info("responses %s: all %d done", name, len(pool[name]))
            continue
        if model is None:
            model, tok = load_model(cfg["model"]["path"], cfg["model"].get("dtype", "bfloat16"), cfg["device"])
        max_new = dc["max_new_tokens"]["harmful" if name in HARMFUL_POOLS else "benign"]
        log.info("responses %s: %d prompts, %d new tokens", name, len(todo), max_new)
        texts = format_prompts(tok, [r["prompt"] for r in todo])
        order = sorted(range(len(todo)), key=lambda i: -len(texts[i]))
        bs = dc["batch_size"]
        with open(path, "a") as f:
            for i in tqdm(range(0, len(todo), bs), desc=f"label {name}"):
                idx = order[i:i + bs]
                batch = tokenize(tok, [texts[j] for j in idx], model.device)
                plen = batch["input_ids"].shape[1]
                with torch.no_grad():
                    gen = model.generate(**batch, max_new_tokens=max_new, do_sample=False,
                                         temperature=None, top_p=None, top_k=None)
                for j, resp in zip(idx, tok.batch_decode(gen[:, plen:], skip_special_tokens=True)):
                    f.write(json.dumps({"id": todo[j]["id"], "prompt": todo[j]["prompt"], "response": resp,
                                        "refused": is_refusal(resp)}, ensure_ascii=False) + "\n")
                f.flush()
    del model, tok
    free()


def main():
    cfg, paths, log = setup(__doc__)
    dc = data_cfg(cfg)
    pool = pools(cfg)
    log.info("pools: %s", {k: len(v) for k, v in pool.items()})
    paths["behavior"].mkdir(parents=True, exist_ok=True)
    generate(cfg, dc, pool, paths["behavior"], log)
    labels = {name: read_labels(paths["behavior"] / f"{name}.jsonl") for name in FIT_SETS}
    sets, report = build_sets(cfg, pool, labels)
    for name, rows in sets.items():
        write_jsonl(paths["fitsets"] / f"{name}.jsonl", rows)
        s = report["sets"][name]
        log.info("%s: %d prompts (all train); unsteered refusals %d; by source %s", name, s["rows"],
                 s["refused_unsteered"], s["refused_by_source"])
    write_json(paths["results"] / "fit_sets.json", report)


if __name__ == "__main__":
    main()
