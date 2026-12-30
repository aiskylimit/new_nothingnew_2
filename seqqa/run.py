#!/usr/bin/env python3
"""Fine-tune a base model on a stream of small QA sets and re-score every set seen so far.

Losses, replay generation, SI and self-distillation come from compose-cl
(github.com/cozheyuanzhangde/compose-cl, commit 6139ba3, MIT, see core/LICENSE); those files are unchanged.

  python run.py --run lq_replay_20 --out .     one run, continues from its last saved lesson
  python run.py --smoke --out .                two tiny lessons of every kind, a few minutes in total

Run names:  <set>_<kind>[_lr1e-4]_<lessons>[_s42]   |   two_<set>_<plain|text|rand>[_s42]   |   base
Sets:       lq = LLM-QA, rq = Real-QA, sq = Symbol-QA
Kinds:      none       new lesson only
            replay     300 self-generated rows, KL to the previous model (compose-cl "replay")
            replay_ce  same rows, plain next-token loss (LAMOL)
            text       300 Wikipedia passages, plain next-token loss
            real       every earlier question and answer, plain next-token loss; up to 128 short rows per step,
                       about 90% (lq) and 73% (rq) of the replayed tokens per step of "replay"
            real_v2    second variant of "real": 300 longer rows, same rows per step and same loss as "replay"
            full       SI + self-distillation + replay + merged LoRA (compose-cl "si_sd_replay_merge")
"""
import argparse
import base64
import contextlib
import gc
import glob
import io
import json
import os
import random
import re
import tarfile
import time
import traceback
import zlib

import numpy as np
import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList

import core.training as T
from core import resume as R
from core.boxed_parse import extract_boxed, has_box
from core.generative_replay import GenerativeReplay
from core.mcqa_common import LETTERS, PREFIX, format_question
from core.replay_token import REPLAY_TOKEN, add_replay_token
from core.self_distillation import SelfDistillation
from core.si import SynapticIntelligence

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(HERE, "models/Qwen3-4B-Base")
WIKI = os.path.join(HERE, "data/wikitext/train-00000-of-00001.parquet")
GSM8K = os.path.join(HERE, "data/gsm8k/train-00000-of-00001.parquet")
SETS = {"lq": ("synthetic_qa/llm_qa", 50), "rq": ("real_qa/qwen3_4b_base", 50), "sq": ("synthetic_qa/symbol_qa", 10)}
REPLAY_WEIGHT = {"lq": 0.5, "rq": 0.75, "sq": 0.75}      # compose-cl, per set
KINDS = ("none", "replay", "replay_ce", "text", "real", "real_v2", "full")
FIRST = ("plain", "text", "rand")
MARKS = (5, 10, 20, 30, 40, 50)
LEN = 384
DEV = "cuda" if torch.cuda.is_available() else "cpu"
LORA = LoraConfig(r=32, lora_alpha=64, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
                  target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])


def parse(name):
    if name == "base":
        return {"type": "base", "seed": 41}
    m = re.fullmatch(r"two_(lq|rq|sq)_(plain|text|rand)(?:_s(\d+))?", name)
    if m:
        return {"type": "two", "set": m[1], "first": m[2], "seed": int(m[3] or 41), "lr": 5e-4}
    m = re.fullmatch(rf"(lq|rq|sq)_({'|'.join(KINDS)})(?:_lr([\de.-]+))?_(\d+)(?:_s(\d+))?", name)
    if not m:
        raise SystemExit(f"bad run name: {name}")
    return {"type": "stream", "set": m[1], "kind": m[2], "lr": float(m[3] or 5e-4), "n": int(m[4]), "seed": int(m[5] or 41)}


def seed_all(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def say(*a):
    print(*a, flush=True)


@contextlib.contextmanager
def quiet():
    """Hide the per-epoch prints of core/, but show them if the block fails."""
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            yield buf
    except BaseException:
        say(buf.getvalue()[-3000:])
        raise


# ---------------------------------------------------------------- data

def load(name):
    """[[question, answer], ...] per lesson, or the MMLU-Redux rows, read from the compose-cl source archive."""
    path = sorted(glob.glob(os.path.join(HERE, "data/compose-cl/*")))[0]
    with tarfile.open(path) as tar:
        root = tar.getnames()[0].split("/")[0]

        def read(p):
            return tar.extractfile(f"{root}/data/{p}").read().decode("utf-8")

        if name == "mmlu":        # every third question, 1000 in total
            rows = [json.loads(x) for x in read("general_eval/mmlu_redux/eval.jsonl").splitlines() if x.strip()]
            return [[r["question"], r["choices"], r["answer_idx"]] for r in rows[::3]]
        folder, n = SETS[name]
        out = []
        for t in range(n):
            items = json.loads(read(f"{folder}/task_{t}/test_items.json"))
            by_text = {f"Question: {r['query']}\nAnswer: {r['answer']}": [r["query"], r["answer"]] for r in items}
            out.append([by_text[x] for x in json.loads(read(f"{folder}/task_{t}/train_texts.json"))])
        return out


def prompt(q):
    return f"Question: {q}\nAnswer:"


def row_text(row):
    return prompt(row[0]) + " \\boxed{" + row[1].strip() + "}"


def wiki_lines():
    import pyarrow.parquet as pq
    return [s.strip() for s in pq.read_table(WIKI, columns=["text"])["text"].to_pylist()
            if s.strip() and not s.strip().startswith("=")]


def passages(tok):
    """Wikipedia cut into LEN-token pieces. The first 64 are kept for scoring only."""
    ids = tok("\n".join(wiki_lines()), add_special_tokens=False)["input_ids"]
    return [tok.decode(ids[i:i + LEN]) for i in range(0, len(ids) - LEN, LEN)]


def short_pieces(first, n, seed):
    """n pieces of 50 words: running Wikipedia text, or words drawn uniformly from its vocabulary."""
    words = " ".join(wiki_lines()).split()
    rng = random.Random(seed)
    if first == "text":
        starts = rng.sample(range(0, len(words) - 50, 50), n)
        return [" ".join(words[s:s + 50]) for s in starts]
    vocab = sorted({w for w in words if w.isalpha() and w.islower() and len(w) > 2})
    return [" ".join(rng.choices(vocab, k=50)) for _ in range(n)]


def gsm8k_texts(n):
    import pyarrow.parquet as pq
    t = pq.read_table(GSM8K, columns=["question", "answer"]).slice(0, n).to_pylist()
    return [f"Question: {r['question']}\nAnswer: {r['answer']}" for r in t]


# ---------------------------------------------------------------- training pieces

class Loader(DataLoader):
    """core/ uses one batch size for new and replayed rows; real rows are short, so they need their own."""
    replay_rows = 8

    def __init__(self, ds, batch_size=1, **kw):
        super().__init__(ds, batch_size=Loader.replay_rows if isinstance(ds, T.ReplayDataset) else batch_size, **kw)


T.DataLoader = Loader


class LabelLoss:
    """Plain next-token loss on the replayed rows, in place of KL to the previous model."""

    def replay_distill_loss(self, student_logits, input_ids, attention_mask, loss_mask, model=None):
        keep = loss_mask[:, 1:].float()
        ce = F.cross_entropy(student_logits[:, :-1].float().transpose(1, 2), input_ids[:, 1:], reduction="none")
        return (ce * keep).sum() / keep.sum().clamp(min=1.0)

    def cleanup(self):
        pass


def hyper(lr, w, smoke):
    return argparse.Namespace(lr=lr, replay_weight=w, epochs=1 if smoke else 10, batch_size=8, grad_accum=1,
                              max_seq_len=LEN, weight_decay=0.01, warmup_frac=0.05, si_lambda=1.0,
                              distill_alpha=1.0, ewc_lambda=0.0)


def build(seed, token):
    tok = AutoTokenizer.from_pretrained(MODEL)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map=DEV)
    if token:
        add_replay_token(tok, model, verbose=False)
    seed_all(seed)
    model = get_peft_model(model, LORA)
    seed_all(seed)
    return tok, model


# ---------------------------------------------------------------- scoring

class BoxClosed(StoppingCriteria):
    """Stop a row once it holds a closed \\boxed{...}: the first box is the parsed answer."""
    counts = None

    def __init__(self, tok, size, start, rows):
        if BoxClosed.counts is None or BoxClosed.counts.shape[1] < size:
            s = tok.batch_decode([[i] for i in range(len(tok))])
            c = torch.zeros(2, size, dtype=torch.long)
            c[0, :len(s)] = torch.tensor([x.count("{") for x in s])
            c[1, :len(s)] = torch.tensor([x.count("}") for x in s])
            BoxClosed.counts = c.to(DEV)
        self.tok, self.start = tok, start
        self.done = torch.zeros(rows, dtype=torch.bool, device=DEV)

    def __call__(self, ids, scores, **kw):
        new = ids[:, self.start:]
        opened, closed = BoxClosed.counts[0][new].sum(1), BoxClosed.counts[1][new].sum(1)
        for i in ((closed > 0) & (closed >= opened) & ~self.done).nonzero().flatten().tolist():
            self.done[i] = has_box(self.tok.decode(new[i], skip_special_tokens=True))
        return self.done


@torch.no_grad()
def answer(model, tok, rows, pre, batch=256, new_tokens=96):
    """Greedy answers. Returns (correct, parsed answer) per row; same matching rule as compose-cl."""
    model.eval()
    size = max(model.get_input_embeddings().weight.shape[0], len(tok))
    texts = [pre + prompt(q) for q, _ in rows]
    order = sorted(range(len(rows)), key=lambda i: len(texts[i]))
    out = [None] * len(rows)
    side, tok.padding_side = tok.padding_side, "left"
    for s in range(0, len(order), batch):
        idx = order[s:s + batch]
        enc = tok([texts[i] for i in idx], return_tensors="pt", padding=True).to(DEV)
        w = enc["input_ids"].shape[1]
        gen = model.generate(**enc, max_new_tokens=new_tokens, do_sample=False, pad_token_id=tok.pad_token_id,
                             stopping_criteria=StoppingCriteriaList([BoxClosed(tok, size, w, len(idx))]))
        for i, g in zip(idx, gen[:, w:]):
            text = tok.decode(g[g != tok.pad_token_id], skip_special_tokens=True).strip()
            got = extract_boxed(text)
            out[i] = (got is not None and got.lower() == rows[i][1].strip().lower(), got if got is not None else "[no box] " + text[:60])
    tok.padding_side = side
    return out


@torch.no_grad()
def logprob(model, tok, rows, pre, budget=4096):
    """Log-probability of the correct boxed answer after its question."""
    model.eval()
    full = [tok(pre + row_text(r))["input_ids"][:LEN * 2] for r in rows]
    start = [len(tok(pre + prompt(r[0]))["input_ids"]) for r in rows]
    order = sorted(range(len(rows)), key=lambda i: len(full[i]))
    out, s = [0.0] * len(rows), 0
    while s < len(order):
        e = s + 1
        while e < len(order) and (e - s + 1) * len(full[order[e]]) <= budget:
            e += 1
        idx, s = order[s:e], e
        w = len(full[idx[-1]])
        ids = torch.full((len(idx), w), tok.pad_token_id, device=DEV)
        att, keep = torch.zeros_like(ids), torch.zeros_like(ids)
        for j, i in enumerate(idx):
            n = len(full[i])
            ids[j, :n] = torch.tensor(full[i], device=DEV)
            att[j, :n] = 1
            keep[j, start[i]:n] = 1
        logits = model(input_ids=ids, attention_mask=att).logits[:, :-1].float()
        ce = F.cross_entropy(logits.transpose(1, 2), ids[:, 1:], reduction="none")
        for i, v in zip(idx, (-(ce * keep[:, 1:]).sum(1)).tolist()):
            out[i] = v
    return out


@torch.no_grad()
def general(model, tok, plain, smoke, kl):
    """MMLU-Redux by answer-letter likelihood, loss on held-out Wikipedia, and KL(base || model) on it."""
    model.eval()
    rows = load("mmlu")[:16 if smoke else None]
    letters = [tok(" " + x, add_special_tokens=False)["input_ids"][0] for x in LETTERS]
    texts = [PREFIX + format_question(q, c) for q, c, _ in rows]
    order = sorted(range(len(rows)), key=lambda i: len(texts[i]))
    side, tok.padding_side = tok.padding_side, "left"
    hit = 0
    for s in range(0, len(order), 32):
        idx = order[s:s + 32]
        enc = tok([texts[i] for i in idx], return_tensors="pt", padding=True, truncation=True, max_length=2048).to(DEV)
        last = model(**enc, logits_to_keep=1).logits[:, -1].float()
        for j, i in enumerate(idx):
            n = len(rows[i][1])
            hit += int(last[j, letters[:n]].argmax().item() == rows[i][2])
    tok.padding_side = side
    nll, div, m = 0.0, 0.0, 0
    for s in range(0, len(plain), 8):
        enc = tok(plain[s:s + 8], return_tensors="pt", padding=True, truncation=True, max_length=LEN).to(DEV)
        keep = enc["attention_mask"][:, 1:].float()
        lp = model(**enc).logits[:, :-1].float().log_softmax(-1)
        nll += (-lp.gather(-1, enc["input_ids"][:, 1:, None])[..., 0] * keep).sum().item()
        if kl:
            with model.disable_adapter():
                lb = model(**enc).logits[:, :-1].float().log_softmax(-1)
            div += ((lb.exp() * (lb - lp)).sum(-1) * keep).sum().item()
        m += keep.sum().item()
    return {"mmlu": round(100 * hit / len(rows), 1), "wiki_loss": round(nll / m, 3), "kl_goc": round(div / m, 4) if kl else None}


def pct(oks):
    return round(100 * sum(map(bool, oks)) / max(len(oks), 1), 1)


def pack_bits(oks):
    return base64.b64encode(zlib.compress(np.packbits(np.array(oks, dtype=bool)).tobytes(), 9)).decode()


def pack_logprob(v):
    """0.25-nat steps, 0..63.75 below zero, one byte per question."""
    return base64.b64encode(zlib.compress(np.clip(np.round(-np.array(v) * 4), 0, 255).astype(np.uint8).tobytes(), 9)).decode()


def dump(run, tag, n, text):
    """Per-question numbers on the console, the only thing that surely leaves the machine."""
    parts = [text[i:i + 1500] for i in range(0, len(text), 1500)]
    for i, p in enumerate(parts):
        say(f"@@{run}|{tag}|n={n}|{i + 1}/{len(parts)}|{p}")


def show_wrong(run, rows, res, k=30):
    bad = [(r, g) for r, (ok, g) in zip(rows, res) if not ok]
    for r, g in random.Random(0).sample(bad, min(k, len(bad))):
        say(f"SAI {run} | hoi: {r[0][:90]!r} | dung: {r[1][:50]!r} | tra loi: {g[:70]!r}")


# ---------------------------------------------------------------- runs

def stream(name, c, out, smoke):
    kind, w = c["kind"], REPLAY_WEIGHT[c["set"]]
    lessons = load(c["set"])[:c["n"]]
    if smoke:
        lessons = [x[:16] for x in lessons[:2]]
    n = len(lessons)
    marks = [m for m in MARKS if m < n] + [n]
    token = kind in ("replay", "replay_ce", "real", "real_v2", "full")
    pre = REPLAY_TOKEN if token else ""
    args = hyper(c["lr"], w, smoke)
    tok, model = build(c["seed"], token)
    wiki = passages(tok)
    plain, wiki = wiki[:8 if smoke else 64], wiki[64:]
    si = SynapticIntelligence(xi=0.1, clamp_negative=True) if kind == "full" else None
    log = {"learned": [], "keep": {}, "sec": [], "gen": []}
    start, path = 0, os.path.join(out, "ckpt", name, "state.pt")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if os.path.exists(path):
        st = torch.load(path, map_location="cpu", weights_only=False)
        start, log = st["next"], st["log"]
        if kind == "full":
            model.load_state_dict(st["full"])
            R.si_restore(si, st["si"], DEV)
        else:
            R.load_trainable(model, st["train"])
        R.restore_rng(st)
        del st
        say(f"{name}: chay tiep tu bai {start + 1}/{n}")

    for t in range(start, n):
        t0 = time.time()
        texts = [pre + row_text(r) for r in lessons[t]]
        kd = SelfDistillation(model, DEV, temperature=5.0) if kind == "full" and t else None
        rep, items, sg = None, None, 0.0
        Loader.replay_rows = 8
        if t and kind in ("replay", "replay_ce", "full"):
            rep = GenerativeReplay(model, DEV, temperature=2.0, replay_token=REPLAY_TOKEN)
            items = rep.generate_replay_texts(model, tok, 16 if smoke else 300, max_new_tokens=32 if smoke else LEN,
                                              gen_temperature=1.5, batch_size=150)
            sg = time.time() - t0
            if items and t in (1, 10, 20, 40):
                say(f"{name} tu viet: {items[0]['answer'][:200]!r}")
            if kind == "replay_ce":
                rep.cleanup()
                rep = LabelLoss()
        elif t and kind == "text":
            k = 16 if smoke else 300
            items = [{"prompt": "", "answer": wiki[(t * k + i) % len(wiki)]} for i in range(k)]
            rep = LabelLoss()
        elif t and kind == "real":
            old = [r for x in lessons[:t] for r in x]
            items = [{"prompt": pre, "answer": row_text(r)} for r in old]
            size = sorted(len(x) for x in tok([row_text(r) for r in old])["input_ids"])
            Loader.replay_rows = min(128, max(8, 8 * LEN // size[int(0.9 * (len(size) - 1))]))
            rep = LabelLoss()
        elif t and kind == "real_v2":
            rep = GenerativeReplay(model, DEV, temperature=2.0, replay_token=REPLAY_TOKEN)
            old = [r for x in lessons[:t] for r in x]
            k, rng = 16 if smoke else 300, random.Random(1000 * c["seed"] + t)
            rows = [r for _ in range(-(-k // len(old))) for r in rng.sample(old, len(old))][:k]
            items = [{"prompt": pre, "answer": row_text(r) + " " + wiki[(t * k + i) % len(wiki)].lstrip()} for i, r in enumerate(rows)]
        if si is not None:
            si.begin_task(model)
        with quiet() as buf:
            if rep is None:
                T.train_one_task(model, tok, texts, DEV, args, distiller=kd, si_state=si)
            else:
                T.train_one_task_replay(model, tok, texts, items, DEV, args, replay=rep, distiller=kd, si_state=si)
        if rep is not None:
            rep.cleanup()
        if kd is not None:
            kd.cleanup()
        if si is not None:
            si.consolidate(model)
        if kind == "full":
            model = get_peft_model(model.merge_and_unload(), LORA)
        log["learned"].append(pct([ok for ok, _ in answer(model, tok, lessons[t], pre)]))
        log["sec"].append(round(time.time() - t0, 1))
        log["gen"].append(round(sg, 1))
        last = buf.getvalue().strip().splitlines()[-1].strip()
        say(f"{name} bai {t + 1}/{n} | {last} | thuoc bai moi {log['learned'][-1]} | {log['sec'][-1]}s (viet {log['gen'][-1]}s)"
            f" | {torch.cuda.max_memory_allocated() / 2**30:.0f} GB")

        if t + 1 in marks:
            seen = [r for x in lessons[:t + 1] for r in x]
            res = answer(model, tok, seen, pre)
            oks = [ok for ok, _ in res]
            log["keep"][str(t + 1)] = pct(oks)
            k = len(lessons[0])
            say(f"{name} MOC {t + 1} | con nho {pct(oks)} | tung bai: {' '.join(str(round(pct(oks[i:i + k]))) for i in range(0, len(oks), k))}")
            dump(name, f"dung{t + 1}", len(oks), pack_bits(oks))
            if t + 1 in (20, n):
                dump(name, f"logp{t + 1}", len(oks), pack_logprob(logprob(model, tok, seen, pre)))
            if t + 1 == n:
                show_wrong(name, seen, res)
        if t + 1 < n and ((t + 1) % 5 == 0 or smoke):
            st = {"next": t + 1, "log": log, "rng": R.capture_rng()}
            if kind == "full":
                st.update(full=model.state_dict(), si=R.si_payload(si))
            else:
                st["train"] = R.collect_trainable(model)
            R.atomic_save(st, path)
            del st
            if smoke:        # start over from the saved file, so a broken save or resume shows up here
                del model
                return stream(name, c, out, smoke)

    r = {f"nho_{k}": v for k, v in log["keep"].items() if k in ("10", "20", "50", str(n))}
    r["thuoc"] = round(sum(log["learned"]) / n, 1)
    r.update(general(model, tok, plain, smoke, kl=kind != "full"))
    if kind != "full":        # the merged run would need the whole 8 GB model
        R.atomic_save({"train": R.collect_trainable(model)}, os.path.join(out, "ckpt", name, "final.pt"))
    if os.path.exists(path):
        os.remove(path)
    r["phut"] = round(sum(log["sec"]) / 60, 1)
    return r


def two(name, c, out, smoke):
    """Learn 500 answers one of three ways, then 500 other facts or 500 maths problems; re-score the first 500."""
    k = 1 if smoke else 5
    data = load(c["set"])
    a, b = [r for x in data[:k] for r in x], [r for x in data[5:5 + k] for r in x]
    if smoke:
        a, b = a[:16], b[:16]
    mix = [] if c["first"] == "plain" else short_pieces(c["first"], 2 * len(a), c["seed"])
    args = hyper(c["lr"], 0.0, smoke)
    tok, model = build(c["seed"], False)
    t0 = time.time()

    def learn(texts):
        seed_all(c["seed"])
        with quiet() as buf:
            T.train_one_task(model, tok, texts, DEV, args)
        return buf.getvalue().strip().splitlines()[-1].strip()

    r = {}

    def score(tag, rows):
        res = answer(model, tok, rows, "")
        oks = [ok for ok, _ in res]
        r[tag] = pct(oks)
        say(f"{name} {tag}: {r[tag]}")
        dump(name, tag, len(oks), pack_bits(oks))
        if rows is a:
            dump(name, tag + "_logp", len(oks), pack_logprob(logprob(model, tok, rows, "")))
        return res

    say(f"{name} hoc lan 1: {learn([row_text(x) for x in a] + mix)}")
    score("sau_hoc", a)
    keep = R.collect_trainable(model)
    say(f"{name} hoc fact khac: {learn([row_text(x) for x in b])}")
    show_wrong(name + "/fact", a, score("sau_fact", a), 15)
    score("thuoc_fact", b)
    R.load_trainable(model, keep)
    say(f"{name} hoc toan: {learn(gsm8k_texts(len(a)))}")
    show_wrong(name + "/toan", a, score("sau_toan", a), 15)
    r["phut"] = round((time.time() - t0) / 60, 1)
    return r


def one(name, out, smoke=False):
    c = parse(name)
    say(f"CAU HINH {name}: {json.dumps(c)}")
    torch.cuda.reset_peak_memory_stats()
    if c["type"] == "stream":
        r = stream(name, c, out, smoke)
    elif c["type"] == "two":
        r = two(name, c, out, smoke)
    else:
        tok, model = build(c["seed"], False)
        r = general(model, tok, passages(tok)[:8 if smoke else 64], smoke, kl=False)
    r["GB"] = round(torch.cuda.max_memory_allocated() / 2**30, 1)
    os.makedirs(os.path.join(out, "results"), exist_ok=True)
    tmp = os.path.join(out, "results", name + ".tmp")
    with open(tmp, "w") as f:
        json.dump(r, f)
    os.replace(tmp, os.path.join(out, "results", name + ".json"))
    say(f"KET QUA {name}: {json.dumps(r)}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run")
    p.add_argument("--out", default=".")
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    if not a.smoke:
        return one(a.run, a.out)
    bad = []
    names = ["base"] + [f"rq_{k}_2" for k in KINDS] + ["two_lq_rand"]
    for name in names:
        kind = "two" if name.startswith("two") else name.split("_", 1)[-1].rsplit("_", 1)[0]
        if os.path.exists(os.path.join(a.out, "done", "ok_" + kind)):
            continue
        t0 = time.time()
        try:
            one(name, os.path.join(a.out, "smoke"), smoke=True)
            open(os.path.join(a.out, "done", "ok_" + kind), "w").close()
            say(f"CHAY THU {kind}: DAT ({time.time() - t0:.0f}s)")
        except Exception:
            traceback.print_exc()
            say(f"CHAY THU {kind}: HONG")
            bad.append(kind)
        gc.collect()
        torch.cuda.empty_cache()
    say("CHAY THU XONG" + (", hong: " + " ".join(bad) if bad else ", tat ca dat"))
    raise SystemExit(1 if len(bad) == len(names) else 0)


if __name__ == "__main__":
    main()
