"""Evaluates one model on the offline benchmarks of Table 1, greedy decoding, one GPU per process.

    python -m sbrpo.evaluate --model <folder> --data <data folder> --config configs/math_1.5b.yaml --out <file.json>

Prompts and scoring follow the tools named in the paper:
    gsm8k, math500   lighteval d3da6b9b (tasks lighteval|gsm8k|0 and math_500, one greedy sample), training system prompt
    crux             ZeroEval 8c1485ed
    mmlu_pro         MMLU-Pro f418b116, evaluate_from_local.py (5-shot chain of thought, no chat template)
    math_val         to choose the settings, not in Table 1: the 4500 problems of the MATH test set that are not in MATH500,
                     prompted and scored like math500
Not here: LiveCodeBench (runs generated code) and AlpacaEval (needs the OpenAI API).
"""

import argparse
import fcntl
import gzip
import json
import random
import re
from pathlib import Path

import pandas as pd
import yaml
from math_verify import ExprExtractionConfig, LatexExtractionConfig, parse, verify

# ---------------------------------------------------------------- GSM8K and MATH500 (lighteval)

MATH_QUERY = (
    "Solve the following math problem efficiently and clearly.  The last line of your response should be of the "
    "following format: 'Therefore, the final answer is: $\\boxed{{ANSWER}}$. I hope it is correct' (without quotes) "
    "where ANSWER is just the final number or expression that solves the problem. Think step by step before "
    "answering.\n\n{problem}"
)


def score_gsm8k(response, answer):
    gold = parse(f" {answer}", extraction_config=[ExprExtractionConfig()], fallback_mode="first_match")
    pred = parse(
        response,
        extraction_config=[ExprExtractionConfig(), LatexExtractionConfig(boxed_match_priority=0)],
        fallback_mode="first_match",
    )
    return float(verify(gold, pred, precision=5))


def score_math500(response, solution):
    config = [ExprExtractionConfig(), LatexExtractionConfig(boxed_match_priority=55)]  # lighteval's default
    gold = parse(solution.strip(), extraction_config=config, fallback_mode="no_fallback")
    pred = parse(response.strip(), extraction_config=config, fallback_mode="no_fallback")
    # lighteval's pass@k passes (pred, gold) and no valid precision, so rounded floats never match. Kept as it is.
    return float(verify(pred, gold, precision="none"))


def math_prompts(tokenizer, system_prompt, queries):
    chats = [[{"role": "system", "content": system_prompt}, {"role": "user", "content": q}] for q in queries]
    return [tokenizer.apply_chat_template(c, tokenize=False, add_generation_prompt=True) for c in chats]


# ---------------------------------------------------------------- CRUXEval-O (ZeroEval)

OEQA = (  # one string per line: some lines end with a space
    "\n"
    "## Question: \n"
    "\n"
    "{question}\n"
    "\n"
    "\n"
    "## Instruction \n"
    "\n"
    "Please answer this question by first reasoning and then providing your answer.\n"
    "Present your reasoning and solution in the following json format. \n"
    'Please show your final answer in the `answer` field, e.g.,`"answer": "42"`.\n'
    "\n"
    "```json\n"
    "{\n"
    '    "reasoning": "___",\n'
    '    "answer": "___"\n'
    "}\n"
    "```\n"
)


def first_json(s):
    depth, start = 0, None
    for i, c in enumerate(s):
        if c == "{":
            if depth == 0:
                start = i
            depth += 1
        elif c == "}" and depth:
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(s[start : i + 1].replace("\n", ""))
                except json.JSONDecodeError:
                    return None
    return None


def json_values(s):
    """extract_values_from_json(..., allow_no_quotes=True) of ZeroEval."""
    found = {}
    for key in ("reasoning", "answer"):
        for pattern, flags in (
            (f'"{key}"\\s*:\\s*"([^"]*?)"', 0),
            (f'"{key}"\\s*:\\s*"(.*?)"', re.DOTALL),
            (f'"{key}"\\s*:\\s*([^,\\s]*)', 0),
            (f"{key}\\s*:\\s*([^,\\s]*)", 0),
        ):
            match = re.search(pattern, s, flags)
            if match:
                found[key] = match.group(1)
                break
    return found


def score_crux(response, answer):
    found = first_json(response)
    if found is None or "answer" not in found:
        found = json_values(response)
    if "answer" not in found:
        return 0.0
    return float(str(found["answer"]).strip("'\"").replace("\n", "\\n") == str(answer).strip("'\""))


# ---------------------------------------------------------------- MMLU-Pro

LETTERS = "ABCDEFGHIJKLMNOP"
MMLU_INTRO = (
    "The following are multiple choice questions (with answers) about {$}. Think step by step and then finish your "
    'answer with "the answer is (X)" where X is the correct letter choice.\n\n\n'
)


def mmlu_example(row, with_answer):
    text = "Question:\n" + row["question"] + "\nOptions:\n"
    text += "".join(f"{LETTERS[i]}. {option}\n" for i, option in enumerate(row["options"]))
    if with_answer:
        return text + row["cot_content"].replace("A: Let's think", "Answer: Let's think") + "\n\n"
    return text + "Answer: Let's think step by step."


def mmlu_prompt(row, shots, n_tokens):
    """5 examples of the same subject, fewer if the prompt would have 2048 tokens or more."""
    for k in range(5, -1, -1):
        text = MMLU_INTRO.replace("{$}", row["category"]) + "\n"
        text += "".join(mmlu_example(s, True) for s in shots[row["category"]][:k]) + mmlu_example(row, False)
        if n_tokens(text) < 2048:
            break
    return text


def mmlu_answer(text):
    for pattern, flags in (
        (r"answer is \(?([A-J])\)?", 0),
        (r".*[aA]nswer:\s*([A-J])", 0),
        (r"\b([A-J])\b(?!.*\b[A-J]\b)", re.DOTALL),
    ):
        match = re.search(pattern, text, flags)
        if match:
            return match.group(1)
    return None


def score_mmlu(rows, responses):
    """A response without an answer gets a random guess, as in the official script (same seed and order)."""
    rng = random.Random(12345)
    scores = [0.0] * len(rows)
    for subject in sorted({r["category"] for r in rows}):
        index = [i for i, r in enumerate(rows) if r["category"] == subject]
        for _ in range(2):  # the official script scores every subject twice and keeps the second result
            for i in index:
                pred = mmlu_answer(responses[i])
                if pred is None:
                    scores[i] = float(rng.randint(0, len(rows[i]["options"]) - 1) == rows[i]["answer_index"])
                else:
                    scores[i] = float(pred == rows[i]["answer"])
    return scores


def load_mmlu(path):
    rows = pd.read_parquet(path).to_dict("records")
    for r in rows:
        r["options"] = [o for o in r["options"] if o != "N/A"]
    return rows


def load_mmlu_examples(data):
    """The 70 worked examples as of 2024-2025 (revision 475d58ba).

    The server can only fetch the current version, in which one answer (question 9) was corrected. It is set back, so
    the prompts are the ones used at the time of the paper.
    """
    rows = load_mmlu(next((data / "mmlu_pro_hf").rglob("validation*.parquet")))
    for r in rows:
        if r["question_id"] == 9:
            r.update(
                answer="B",
                answer_index=1,
                cot_content="A: Let's think step by step. We refer to Wikipedia articles on virology for help. Paroviruses "
                "are highly impactful because they do not have nucleic acid. The answer is (B).",
            )
    return rows


# ---------------------------------------------------------------- all benchmarks

ROWS = {"gsm8k": 1319, "math500": 500, "crux": 800, "mmlu_pro": 12032, "math_val": 4500}


def load_rows(name, data):
    """The questions of a benchmark, in the order of the saved responses."""
    if name == "math500":
        return [json.loads(line) for line in open(data / "math500/test.jsonl")]
    if name == "math_val":
        test = {r["problem"] for r in load_rows("math500", data)}
        rows = pd.read_parquet(data / "math_val/test-00000-of-00001.parquet").to_dict("records")
        return [r for r in rows if r["problem"] not in test]
    if name == "mmlu_pro":
        return load_mmlu(data / "mmlu_pro/test-00000-of-00001.parquet")
    return pd.read_parquet(data / name / "test-00000-of-00001.parquet").to_dict("records")


def build(name, data, tokenizer, system_prompt):
    """Returns prompts, a function responses -> scores, and the sampling limits."""
    if name not in ROWS:
        raise ValueError(f"unknown benchmark {name!r}")
    rows = load_rows(name, data)
    if len(rows) != ROWS[name]:
        raise ValueError(f"{name}: {len(rows)} rows instead of {ROWS[name]}")
    if name == "gsm8k":
        prompts = math_prompts(tokenizer, system_prompt, [f"Question: {r['question']}\nAnswer:" for r in rows])
        score = lambda out: [score_gsm8k(o, r["answer"]) for o, r in zip(out, rows)]
        sampling = dict(max_tokens=3072)
    elif name in ("math500", "math_val"):
        prompts = math_prompts(tokenizer, system_prompt, [MATH_QUERY.format(problem=r["problem"]) for r in rows])
        score = lambda out: [score_math500(o, r["solution"]) for o, r in zip(out, rows)]
        sampling = dict(max_tokens=3072)
    elif name == "crux":
        chats = [[{"role": "user", "content": OEQA.replace("{question}", r["question"])}] for r in rows]
        prompts = [tokenizer.apply_chat_template(c, tokenize=False, add_generation_prompt=True) for c in chats]
        score = lambda out: [score_crux(o, r["answer"]) for o, r in zip(out, rows)]
        sampling = dict(max_tokens=4096, stop_token_ids=[tokenizer.convert_tokens_to_ids("<|im_end|>")])
    else:  # mmlu_pro
        shots = {}
        for r in load_mmlu_examples(data):
            shots.setdefault(r["category"], []).append(r)
        prompts = [mmlu_prompt(r, shots, lambda text: len(tokenizer(text)["input_ids"])) for r in rows]
        score = lambda out: score_mmlu(rows, out)
        sampling = dict(max_tokens=2048, stop=["Question:"])
    return prompts, score, sampling


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--benchmarks", nargs="+", default=list(ROWS))
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.5)
    args = parser.parse_args()

    results = json.loads(args.out.read_text()) if args.out.exists() else {}
    todo = [b for b in args.benchmarks if b not in results]
    if not todo:
        return
    from vllm import LLM, SamplingParams

    system_prompt = yaml.safe_load(open(args.config))["system_prompt"]
    llm = LLM(
        model=args.model,
        dtype="bfloat16",
        max_model_len=8192,
        gpu_memory_utilization=args.gpu_memory_utilization,
    )
    for name in todo:
        prompts, score, sampling = build(name, args.data, llm.get_tokenizer(), system_prompt)
        outputs = [o.outputs[0] for o in llm.generate(prompts, SamplingParams(temperature=0, **sampling), use_tqdm=False)]
        texts = [o.text for o in outputs]
        scores = score(texts)
        results[name] = {
            "score": sum(scores) / len(scores),
            "cut": sum(o.finish_reason == "length" for o in outputs) / len(outputs),  # reached max_tokens
            "mean_tokens": sum(len(o.token_ids) for o in outputs) / len(outputs),
        }
        with gzip.open(args.out.with_name(f"{args.out.stem}.{name}.jsonl.gz"), "wt") as f:
            for text, s in zip(texts, scores):
                f.write(json.dumps({"score": s, "response": text}, ensure_ascii=False) + "\n")
        with open(f"{args.out}.lock", "w") as lock:  # a second process may score other benchmarks of this model
            fcntl.flock(lock, fcntl.LOCK_EX)
            saved = json.loads(args.out.read_text()) if args.out.exists() else {}
            args.out.write_text(json.dumps({**saved, name: results[name]}, indent=1))  # an interrupted run continues here
        print(f"{args.out.stem} {name}: {json.dumps(results[name])}", flush=True)


if __name__ == "__main__":
    main()
