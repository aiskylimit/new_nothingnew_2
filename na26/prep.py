"""Build the SFT prompt set (with human answers) and the eval prompt set."""
import argparse
import os
import random

import pandas as pd

from common import DATA, OUT, find_files, write_jsonl


def sft_set(n, seed):
    files = [f for f in find_files(os.path.join(DATA, "oasst2"), "*.parquet") if "train" in os.path.basename(f)]
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    roots = df[(df.parent_id.isna()) & (df.lang == "en") & (df.role == "prompter")]
    best = df[(df.role == "assistant") & (df["rank"] == 0)].drop_duplicates("parent_id")
    m = roots.merge(best[["parent_id", "text"]], left_on="message_id", right_on="parent_id", suffixes=("", "_ans"))
    m = m[(m.text.str.len() < 2000) & (m.text_ans.str.len() < 4000)]
    rows = [{"id": f"oa-{r.message_id}", "prompt": r.text, "human": r.text_ans} for r in m.itertuples()]
    rows.sort(key=lambda r: r["id"])
    random.Random(seed).shuffle(rows)
    return rows[:n]


def eval_set():
    nb = pd.read_parquet([f for f in find_files(os.path.join(DATA, "novelty-bench"), "*.parquet") if "curated" in os.path.basename(f)][0])
    ic = pd.read_parquet(find_files(os.path.join(DATA, "infinite-chats-eval"), "*.parquet")[0])
    rows = [{"id": r.id, "prompt": r.prompt, "set": "nb_curated"} for r in nb.itertuples()]
    rows += [{"id": f"ic-{i}", "prompt": q, "set": "infinity_chat"} for i, q in enumerate(ic["query"])]
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_sft", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    s = sft_set(a.n_sft, a.seed)
    e = eval_set()
    write_jsonl(os.path.join(OUT, "prompts", "sft.jsonl"), s)
    write_jsonl(os.path.join(OUT, "prompts", "eval.jsonl"), e)
    print(f"prep: sft={len(s)} eval={len(e)}")
