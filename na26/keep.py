"""Prompt ids usable for SFT: every teacher has >= 1 complete (not length-truncated) sample.
The same id set is used for every source (incl. human), so conditions share prompts."""
import json
import os

from common import OUT, TEACHERS, read_jsonl

ok = None
for k in TEACHERS:
    ids = {r["id"] for r in read_jsonl(os.path.join(OUT, "teacher", f"{k}.sft.jsonl"))
           if any(f != "length" for f in r["finish"])}
    print(f"keep: {k} has complete samples for {len(ids)} prompts")
    ok = ids if ok is None else ok & ids
with open(os.path.join(OUT, "prompts", "sft_keep.json"), "w") as f:
    json.dump(sorted(ok), f)
print(f"keep: {len(ok)} prompts usable by all teachers")
