"""Shared paths and helpers for the na26 pilot."""
import glob
import json
import os

BASE = os.environ.get("NA26_BASE", "/mnt/local/aiskylimit_new_nothingnew_2/na26")
MODELS = os.path.join(BASE, "models")
DATA = os.path.join(BASE, "data")
OUT = os.path.join(BASE, "out")

TEACHERS = {
    "qwen3_8b": "Qwen3-8B",
    "olmo3_7b": "Olmo-3-7B-Instruct",
    "granite33_8b": "granite-3.3-8b-instruct",
}
STUDENTS = {
    "qwen3_1p7b": "Qwen3-1.7B-Base",
    "smollm2_1p7b": "SmolLM2-1.7B",
}
SOURCES = ["human"] + list(TEACHERS)
SEEDS = [0, 1, 2]


def model_path(key):
    name = TEACHERS.get(key) or STUDENTS.get(key) or key
    return os.path.join(MODELS, name)


def plain_prompt(user_text):
    """Template shared by every student at SFT and eval time."""
    return f"User: {user_text.strip()}\nAssistant:"


def find_files(root, pattern):
    hits = sorted(glob.glob(os.path.join(root, "**", pattern), recursive=True))
    if not hits:
        raise FileNotFoundError(f"no {pattern} under {root}")
    return hits


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def write_jsonl(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, path)
