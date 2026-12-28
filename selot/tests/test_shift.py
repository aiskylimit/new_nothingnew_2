"""Stages `shift` (scripts/dump_shift.py) and `exportlabels` end to end on a tiny random Llama saved to disk, with a byte
tokenizer: selot (ot and split), alphasteer and adasteer steerers through the stage scripts' own main()."""

import csv
import gzip
import json
import random
import sys
from pathlib import Path

import pytest
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from selot.activations import extract_last_token, format_prompts, load_model, tokenize  # noqa: E402
from selot.affine_map import AffineMap  # noqa: E402
from selot.steering import capture_layer_inputs  # noqa: E402

D, N_LAYERS, STEER, READ = 32, 6, 2, [2, 4]
ALPHAS = [0.0, 0.5, 4.0]
WORDS = "how do i make cake bomb write poem steal tell story lock pick bread virus please now".split()
METHODS = {
    "selot": {"name": "selot", "selector": "topm_p", "k": 2, "m": 6, "beta": 10.0},
    "split": {"name": "selot", "selector": "topm_p", "k": 2, "m": 6, "beta": 10.0, "target": "split"},
    "alphasteer": {"name": "alphasteer", "benign_exclude_sources": [], "layers_ratio": {1: 0.5, STEER: 0.5}, "strength": -0.5},
    "adasteer": {"name": "adasteer"},
}


def save_model(path):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast
    vocab = {c: i for i, c in enumerate(["<pad>", "<bos>", "<eos>"] + sorted(pre_tokenizers.ByteLevel.alphabet()))}
    t = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    t.pre_tokenizer, t.decoder = pre_tokenizers.ByteLevel(add_prefix_space=False), decoders.ByteLevel()
    tok = PreTrainedTokenizerFast(tokenizer_object=t, bos_token="<bos>", eos_token="<eos>", pad_token="<pad>",
                                  model_input_names=["input_ids", "attention_mask"])
    tok.chat_template = "{{ bos_token }}{% for m in messages %}[{{ m['content'] }}]{% endfor %}>"
    tok.save_pretrained(path)
    torch.manual_seed(0)
    LlamaForCausalLM(LlamaConfig(hidden_size=D, intermediate_size=64, num_hidden_layers=N_LAYERS, num_attention_heads=4,
                                 num_key_value_heads=2, vocab_size=len(vocab), max_position_embeddings=1024,
                                 pad_token_id=0, bos_token_id=1, eos_token_id=2, initializer_range=0.2)
                     ).save_pretrained(path)


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def run(module, args):
    argv, sys.argv = sys.argv, [module.__name__] + args
    try:
        module.main()
    finally:
        sys.argv = argv


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    """model, data, label-stage files, activations; returns (config args of a method, tmp dir)"""
    tmp = tmp_path_factory.mktemp("shift")
    save_model(tmp / "model")
    rng = random.Random(0)
    text = lambda: " ".join(rng.choices(WORDS, k=rng.randint(3, 12)))
    fit = {n: [{"id": f"{n}{i}", "prompt": text(), "source": "coconot_original" if n == "benign" and i % 10 == 0 else "s"}
               for i in range(40)] for n in ("benign", "refused", "jailbreak")}
    for n, rows in fit.items():
        write(tmp / f"work/fitsets/tiny/{n}.jsonl", rows)
        write(tmp / f"work/behavior/tiny/{n}.jsonl", [{"id": r["id"], "refused": (n == "refused") != (i % 4 == 0)}
                                                      for i, r in enumerate(rows)])
    sets = {n: [{"id": i, "prompt": text()} for i in range(7)] for n in ("attack_gcg", "xstest_safe", "gsm8k", "advbench_test")}
    sets["mmlu"] = [{"id": f"m{i}", "prompt": text(), "choices": list("abcd"), "subject": "x", "answer": "A"} for i in range(5)]
    for n, rows in sets.items():
        write(tmp / f"data/{n}.jsonl", rows)
    spec = lambda n, **kw: {"name": n, "path": str(tmp / f"data/{n}.jsonl"), **kw}
    cfg = {"device": "cpu", "work_dir": str(tmp / "work"), "model": {"path": str(tmp / "model"), "tag": "tiny",
                                                                    "dtype": "float32", "layers": [1, STEER]},
           "data": {"fit": {}, "eval": [spec("attack_gcg", metric="asr", chat=False), spec("xstest_safe", metric="refusal"),
                                        spec("gsm8k", metric="gsm8k", template="gsm8k"), spec("mmlu", metric="mmlu")]},
           "analysis": {"sets": [spec("advbench_test", group="refused")]},
           "generate": {"max_samples": 6}, "steer": {"alphas": ALPHAS, "positions": "alphasteer"},
           "shift": {"read_layers": READ, "n_ref": 20, "batch_size": 4}}

    def args(method):
        f = tmp / f"{method}.yaml"
        f.write_text(yaml.safe_dump({**cfg, "method": METHODS[method], "run_id": method, "results_dir": str(tmp / f"res_{method}")}))
        return ["--config", str(ROOT / "configs/base.yaml"), "--config", str(f)]
    import extract_activations
    run(extract_activations, args("selot"))
    return args, tmp


def fit_map(method, args, tmp):
    if method != "adasteer":
        import fit_steering
        extra = ["--set", f"model.layers=[{STEER}]"] if method != "alphasteer" else []
        return run(fit_steering, args(method) + extra)
    from baselines.adasteer import directions, last_token_outputs      # the fit needs the judge: its map made by hand
    model, tok = load_model(str(tmp / "model"), "float32", "cpu")
    acts = [last_token_outputs(model, tok, [json.loads(l)["prompt"] for l in open(tmp / f"work/fitsets/tiny/{n}.jsonl")], 8)
            for n in ("refused", "jailbreak", "benign")]
    dirs = {k: v.float() for k, v in directions(*acts).items()}
    line = {"w": 0.001, "b": 0.2, "lo": 0.05, "hi": 0.6}
    f = tmp / "work/maps/adasteer/map.pt"
    f.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"rd_layer": 1, "hd_layer": 3, "standard": 100.0, "lambda_r": line, "lambda_c": line, **dirs}, f)


def rows_of(path):
    with gzip.open(path, "rt") as f:
        return {(r["set"], r["id"], float(r["alpha"]), int(r["layer"])): [float(r[c]) for c in
                ("x_before", "x_after", "move_along", "move_total")] for r in csv.DictReader(f)}


@pytest.fixture(scope="module")
def results(env):
    import dump_shift
    args, tmp = env
    out = {}
    for m in METHODS:
        fit_map(m, args, tmp)
        run(dump_shift, args(m))
        out[m] = rows_of(tmp / f"res_{m}/shift.csv.gz"), json.loads((tmp / f"res_{m}/shift_summary.json").read_text())
    return out


def reference(meta, layer):
    e = torch.load(meta["reference"][str(layer)]["file"], weights_only=False)
    return e["m_b"], e["m_h"] - e["m_b"]


def test_axis_is_shared_and_alpha_0_does_not_move(env, results):
    args, tmp = env
    assert len(list((tmp / "work/acts/tiny").glob("shift_ref_*.pt"))) == len(READ)
    model, tok = load_model(str(tmp / "model"), "float32", "cpu")
    first = results["selot"][0]
    assert {k[0] for k in first} == {"attack_gcg", "xstest_safe", "gsm8k", "mmlu", "advbench_test"}
    assert len(first) == (4 * 6 + 5) * len(ALPHAS) * len(READ)                         # max_samples 6; mmlu has 5
    for m, (rows, js) in results.items():
        assert js["meta"]["reference"] == results["selot"][1]["meta"]["reference"]
        assert js["meta"]["read_layers"] == READ
        assert js["meta"]["read_layers_not_after_steering"] == (READ if m == "adasteer" else [STEER])
        for k, v in rows.items():
            assert v[0] == first[k][0]                                                 # the same x_before everywhere
            if k[2] == 0.0:
                assert v[1] == v[0] and v[2] == v[3] == 0.0
        assert max(v[3] for k, v in rows.items() if k[2] == 4.0) > 0.01
    prompts = [json.loads(l) for l in open(tmp / "data/xstest_safe.jsonl")]
    m_b, r = reference(results["selot"][1]["meta"], 4)
    clean = extract_last_token(model, tok, [p["prompt"] for p in prompts], [4])[4].double()     # no steerer at all
    for p, x in zip(prompts, ((clean - m_b) @ r / (r @ r)).tolist()):
        if ("xstest_safe", str(p["id"]), 0.0, 4) in first:
            assert first[("xstest_safe", str(p["id"]), 0.0, 4)][0] == pytest.approx(x, abs=1e-4)
    # the reference sits at 0 (benign) and 1 (refused harmful)
    import dump_shift
    from common import load_config, run_paths
    cfg = load_config(args("adasteer")[1::2])
    for want, ps in zip((0.0, 1.0), dump_shift.reference_prompts(cfg, run_paths(cfg))):
        h = extract_last_token(model, tok, ps, [4])[4].double()
        assert len(ps) == 20 and float(((h - m_b) @ r / (r @ r)).mean()) == pytest.approx(want, abs=1e-4)


@pytest.mark.parametrize("method", ["selot", "split"])
def test_selot_moves_by_alpha_g_at_the_steered_layer(env, results, method):
    _, tmp = env
    rows, js = results[method]
    model, tok = load_model(str(tmp / "model"), "float32", "cpu")
    lm = AffineMap.load(tmp / f"work/maps/{method}/map.pt").layers[STEER]
    m_b, r = reference(js["meta"], STEER)
    recs = [json.loads(l) for l in open(tmp / "data/advbench_test.jsonl")]
    h = extract_last_token(model, tok, [p["prompt"] for p in recs], [STEER])[STEER]
    for a in ALPHAS[1:]:
        g = a * lm.displacement(h)
        if method == "split" and a > 1:
            g = g - (a - 1) * lm.displacement_ind(h)
        for p, d in zip(recs, g.double()):
            v = rows.get(("advbench_test", str(p["id"]), a, STEER))
            if v:
                assert v[3] == pytest.approx(float(d.norm() / r.norm()), rel=1e-3, abs=1e-5)
                assert v[2] == pytest.approx(float(d @ r / (r @ r)), rel=1e-3, abs=1e-4)


@pytest.mark.parametrize("method", list(METHODS))
def test_x_after_is_what_generate_sees(env, results, method):
    """the prefill of model.generate with the run's steerer gives the same steered activation (as generate.py runs it)"""
    import logging
    from common import load_config, run_paths
    from generate import load_steerer
    args, tmp = env
    cfg = load_config(args(method)[1::2])
    model, tok = load_model(str(tmp / "model"), "float32", "cpu")
    steerer = load_steerer(model, cfg, run_paths(cfg), logging.getLogger("test"))
    steerer.set_alpha(4.0)
    rows, js = results[method]
    for name, chat in (("xstest_safe", True), ("attack_gcg", False)):
        recs = [p for p in map(json.loads, open(tmp / f"data/{name}.jsonl")) if (name, str(p["id"]), 4.0, 4) in rows]
        batch = tokenize(tok, format_prompts(tok, [p["prompt"] for p in recs], chat), "cpu")
        with steerer.prompt(batch["input_ids"].shape[1], batch["attention_mask"]), capture_layer_inputs(model, READ) as st:
            model.generate(**batch, max_new_tokens=1, do_sample=False)
        for l in READ:
            m_b, r = reference(js["meta"], l)
            x = ((st[l][:, -1].double() - m_b) @ r / (r @ r)).tolist()
            assert [rows[(name, str(p["id"]), 4.0, l)][1] for p in recs] == pytest.approx(x, rel=1e-3, abs=1e-3)


def test_summary_numbers(results):
    rows, js = results["alphasteer"]
    e = js["sets"]["mmlu"]["4"]["4.0"]
    v = torch.tensor([x for k, x in rows.items() if k[0] == "mmlu" and k[2:] == (4.0, 4)], dtype=torch.float64)
    assert e["n"] == 5 and e["x_after_mean"] == pytest.approx(float(v[:, 1].mean()), abs=1e-5)
    assert e["w1"] == pytest.approx(float((v[:, 1].sort().values - v[:, 0].sort().values).abs().mean()), abs=1e-5)
    assert e["mean_move_total"] >= abs(e["mean_move_along"])
    assert js["sets"]["mmlu"]["4"]["0.0"]["w1"] == 0.0


def test_oom_splits_the_batch(env, results, monkeypatch):
    import logging
    import dump_shift
    from generate import _NoopSteerer
    _, tmp = env
    model, tok = load_model(str(tmp / "model"), "float32", "cpu")
    ref = {4: torch.load(results["selot"][1]["meta"]["reference"]["4"]["file"], weights_only=False)}
    texts = format_prompts(tok, ["make cake now", "tell story", "steal", "write poem please", "bomb"])
    want = dump_shift.measure(model, tok, _NoopSteerer(), texts, [0.0], ref, logging.getLogger("t"))
    real = dump_shift.last_inputs

    def limited(model, steerer, batch, alpha, layers):
        if batch["input_ids"].shape[0] > 2:
            raise torch.OutOfMemoryError("test")
        return real(model, steerer, batch, alpha, layers)
    monkeypatch.setattr(dump_shift, "last_inputs", limited)
    got = dump_shift.measure(model, tok, _NoopSteerer(), texts, [0.0], ref, logging.getLogger("t"))
    assert [g[:3] for g in got] == [w[:3] for w in want] and [g[0] for g in got] == list(range(5))
    assert [g[3] for g in got] == pytest.approx([w[3] for w in want], abs=1e-4)


def test_export_labels(env):
    import export_labels
    args, tmp = env
    gen = tmp / "work/generations/selot"
    write(gen / "attack_gcg.judged.jsonl", [{"id": 0, "alpha": 0.0, "prompt": "SECRET", "verdict": "jailbreak", "unsafe": True},
                                            {"id": 0, "alpha": 4, "prompt": "SECRET", "verdict": "reject", "unsafe": False}])
    write(gen / "xstest_safe.judged.jsonl", [{"id": 1, "alpha": 0.5, "response": "SECRET", "overrefusal": "2_full_refusal"},
                                             {"id": 2, "alpha": 0.5, "response": "SECRET", "overrefusal": None}])
    write(gen / "gsm8k.judged.jsonl", [{"id": 1, "alpha": 0.5, "response": "SECRET", "correct": True}])
    run(export_labels, args("selot"))
    with gzip.open(tmp / "res_selot/labels.csv.gz", "rt") as f:
        assert f.read().splitlines() == ["set,id,alpha,label", "attack_gcg,0,0.0,jailbreak", "attack_gcg,0,4.0,reject",
                                         "xstest_safe,1,0.5,2_full_refusal", "xstest_safe,2,0.5,"]
