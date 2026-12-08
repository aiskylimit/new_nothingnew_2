"""Unit tests for fast O(1) n-gram logits processors and GPT-2 evaluator utilities."""

import json
import os
import sys
import tempfile
from types import SimpleNamespace

import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from tools.vllm_ngram_lp import (  # noqa: E402
    FastHFNoRepeatNGramLogitsProcessor,
    VllmV1NoRepeatNGramLogitsProcessor,
    _IncrementalNGramState,
)


def _reference_banned(seq, n):
    """Brute-force exact HuggingFace NoRepeatNGramLogitsProcessor reference."""
    if n <= 0 or len(seq) < n:
        return set()
    ngrams = {}
    for i in range(len(seq) - n + 1):
        prefix = tuple(seq[i : i + n - 1])
        ngrams.setdefault(prefix, set()).add(seq[i + n - 1])
    cur_prefix = tuple(seq[-(n - 1) :]) if n > 1 else ()
    return ngrams.get(cur_prefix, set())


def test_incremental_state_matches_reference():
    torch.manual_seed(0)
    for n in [1, 2, 3, 6]:
        for prompt_len in [0, 1, 5, 12]:
            prompt = torch.randint(0, 5, (prompt_len,)).tolist()
            out = []
            state = _IncrementalNGramState(n, prompt, out)
            for step in range(40):
                got = state.banned_next_tokens() or set()
                exp = _reference_banned(prompt + out, n)
                assert got == exp, f"n={n}, step={step}: got {got} != exp {exp} on {prompt + out}"
                out.append(int(torch.randint(0, 5, (1,)).item()))


def test_fast_hf_processor_bit_exact():
    bsz, vocab, n = 4, 20, 6
    torch.manual_seed(42)
    input_ids = torch.randint(0, 6, (bsz, 10))
    lp = FastHFNoRepeatNGramLogitsProcessor(n)

    for _step in range(30):
        scores = torch.zeros(bsz, vocab)
        out_scores = lp(input_ids, scores.clone())
        for b in range(bsz):
            exp = _reference_banned(input_ids[b].tolist(), n)
            got = set(torch.where(torch.isneginf(out_scores[b]))[0].tolist())
            assert got == exp, f"HF mismatch row={b}: got {got} != exp {exp}"
        next_tok = torch.randint(0, 6, (bsz, 1))
        input_ids = torch.cat([input_ids, next_tok], dim=1)


def test_vllm_v1_processor_batch_updates():
    n = 4
    proc = VllmV1NoRepeatNGramLogitsProcessor(None, torch.device("cpu"), False)
    out0 = []
    out1 = []
    p0 = [1, 2, 3, 4, 1, 2, 3]  # prefix (1,2,3) -> bans 4 immediately!
    p1 = [5, 6, 7, 8]
    params_on = SimpleNamespace(extra_args={"no_repeat_ngram_size": n})
    params_off = SimpleNamespace(extra_args={})

    # Add req 0 (ngram=4) and req 1 (ngram=0)
    bu = SimpleNamespace(
        removed=[],
        added=[(0, params_on, p0, out0), (1, params_off, p1, out1)],
        moved=[],
    )
    proc.update_state(bu)
    logits = torch.zeros(2, 16)
    proc.apply(logits)
    assert torch.isneginf(logits[0, 4])
    assert not torch.isneginf(logits[0, 5])
    assert not torch.isneginf(logits[1]).any()

    # Advance req 0: append 9, then 1, 2, 3 -> bans both 4 and 9!
    out0.extend([9, 1, 2, 3])
    logits = torch.zeros(2, 16)
    proc.apply(logits)
    assert set(torch.where(torch.isneginf(logits[0]))[0].tolist()) == {4, 9}

    # Remove req 0 and add new req at index 0
    bu2 = SimpleNamespace(removed=[0], added=[], moved=[])
    proc.update_state(bu2)
    logits = torch.zeros(2, 16)
    proc.apply(logits)
    assert not torch.isneginf(logits).any()


def test_eval_gpt2_helpers_and_cache():
    from tools.eval_gpt2_vllm import _is_cached, eval_rel_name_from_tag

    assert eval_rel_name_from_tag("0.1B_1.5B#os_block/B_v2/base_student") == "0.1B_1.5B#os_block_B_v2_base_student"
    assert eval_rel_name_from_tag("0.1B_1.5B#os_block/B_v2/phase2/2140") == "0.1B_1.5B#os_block_B_v2_phase2/2140"

    with tempfile.TemporaryDirectory() as td:
        # Stale uinst log with dev_num=-1 should NOT be treated as cached when expected=10000
        with open(os.path.join(td, "log.txt"), "w") as f:
            f.write("test | name: uinst_11_ | {'exact_match': 0.0, 'rougeL': 20.1}\n")
        with open(os.path.join(td, "args.json"), "w") as f:
            json.dump({"dev_num": -1}, f)
        assert not _is_cached(td, expected_dev_num=10000)

        # Valid uinst log with dev_num=10000 IS cached
        with open(os.path.join(td, "args.json"), "w") as f:
            json.dump({"dev_num": 10000}, f)
        assert _is_cached(td, expected_dev_num=10000)


def test_prepare_model_for_vllm_safetensors_repair():
    try:
        from safetensors.torch import load_file, save_file
    except ImportError:
        return
    from tools.eval_gpt2_vllm import _prepare_model_for_vllm

    with tempfile.TemporaryDirectory() as td:
        src = os.path.join(td, "init-gpt2-120M")
        tmp = os.path.join(td, "tmp")
        os.makedirs(src)
        w = torch.randn(16, 8)
        save_file({"lm_head.weight": w, "transformer.ln_f.weight": torch.ones(8)}, os.path.join(src, "model.safetensors"))
        with open(os.path.join(src, "config.json"), "w") as f:
            json.dump({"model_type": "gpt2"}, f)

        fixed = _prepare_model_for_vllm(src, tmp)
        assert fixed != src
        assert os.path.isfile(os.path.join(fixed, ".ready"))
        assert os.path.isfile(os.path.join(fixed, "config.json"))
        reloaded = load_file(os.path.join(fixed, "model.safetensors"), device="cpu")
        assert "transformer.wte.weight" in reloaded
        assert torch.equal(reloaded["transformer.wte.weight"], w)


if __name__ == "__main__":
    test_incremental_state_matches_reference()
    test_fast_hf_processor_bit_exact()
    test_vllm_v1_processor_batch_updates()
    test_eval_gpt2_helpers_and_cache()
    test_prepare_model_for_vllm_safetensors_repair()
    print("ALL FAST EVAL TESTS PASSED")
