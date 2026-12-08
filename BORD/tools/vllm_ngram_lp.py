"""O(1)-per-step no-repeat n-gram logits processors for vLLM V1 and HuggingFace.

Matches HuggingFace ``NoRepeatNGramLogitsProcessor`` semantics (banning any token
that would form an already-seen n-gram over ``prompt_token_ids + output_token_ids``),
while avoiding HF's O(batch * seq_len) per-step Python rescan and per-row GPU sync.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import torch

try:
    from vllm.v1.sample.logits_processor import (
        BatchUpdate,
        LogitsProcessor as _VllmBaseLogitsProcessor,
        MoveDirectionality,
    )
except ImportError:
    try:
        from vllm.v1.sample.logits_processor.interface import (
            BatchUpdate,
            LogitsProcessor as _VllmBaseLogitsProcessor,
            MoveDirectionality,
        )
    except ImportError:
        BatchUpdate = Any  # type: ignore[assignment,misc]
        MoveDirectionality = None  # type: ignore[assignment]
        _VllmBaseLogitsProcessor = object  # type: ignore[assignment,misc]


def _get_int_arg(extra_args: Optional[Dict[str, Any]], key: str) -> int:
    if isinstance(extra_args, dict):
        val = extra_args.get(key)
        if val is not None:
            try:
                return max(0, int(val))
            except (TypeError, ValueError):
                return 0
    return 0


class _IncrementalNGramState:
    """Tracks all n-grams seen in a single sequence in amortized O(1) per decode step."""

    __slots__ = ("n", "prompt_tail", "output_tok_ids", "seen_len", "ngrams")

    def __init__(self, n: int, prompt_tok_ids: Sequence[int], output_tok_ids: List[int]):
        self.n = int(n)
        self.output_tok_ids = output_tok_ids
        self.seen_len = 0
        self.ngrams: Dict[Tuple[int, ...], Set[int]] = {}
        if self.n <= 0:
            self.prompt_tail: Tuple[int, ...] = ()
            return

        prompt_list = list(prompt_tok_ids)
        # Seed all n-grams already present inside the prompt (matching HF semantics).
        plen = len(prompt_list)
        if plen >= self.n:
            n_minus_1 = self.n - 1
            for i in range(plen - self.n + 1):
                prefix = tuple(prompt_list[i : i + n_minus_1])
                nxt = prompt_list[i + n_minus_1]
                bucket = self.ngrams.get(prefix)
                if bucket is None:
                    self.ngrams[prefix] = {nxt}
                else:
                    bucket.add(nxt)

        # Keep only the last (n - 1) prompt tokens so boundary n-grams crossing
        # prompt -> output are tracked without copying the whole prompt on every step.
        self.prompt_tail = tuple(prompt_list[-(self.n - 1) :]) if self.n > 1 else ()
        if output_tok_ids:
            self._advance_to(len(output_tok_ids))

    def _token_at(self, idx: int) -> int:
        pt_len = len(self.prompt_tail)
        if idx < pt_len:
            return self.prompt_tail[idx]
        return self.output_tok_ids[idx - pt_len]

    def _advance_to(self, out_len: int) -> None:
        if self.n <= 0 or out_len <= self.seen_len:
            return
        pt_len = len(self.prompt_tail)
        n = self.n
        n_minus_1 = n - 1
        # Add any new n-grams ending at output positions [self.seen_len .. out_len - 1]
        for pos in range(self.seen_len, out_len):
            end = pt_len + pos + 1  # exclusive index in (prompt_tail + output_tok_ids)
            if end < n:
                continue
            start = end - n
            prefix = tuple(self._token_at(j) for j in range(start, start + n_minus_1))
            nxt = self._token_at(end - 1)
            bucket = self.ngrams.get(prefix)
            if bucket is None:
                self.ngrams[prefix] = {nxt}
            else:
                bucket.add(nxt)
        self.seen_len = out_len

    def banned_next_tokens(self) -> Optional[Set[int]]:
        if self.n <= 0:
            return None
        out_len = len(self.output_tok_ids)
        if out_len > self.seen_len:
            self._advance_to(out_len)
        total_len = len(self.prompt_tail) + out_len
        n_minus_1 = self.n - 1
        if total_len < n_minus_1:
            return None
        if n_minus_1 == 0:
            return self.ngrams.get(())
        prefix = tuple(self._token_at(j) for j in range(total_len - n_minus_1, total_len))
        return self.ngrams.get(prefix)


class VllmV1NoRepeatNGramLogitsProcessor(_VllmBaseLogitsProcessor):
    """vLLM V1 batch-level LogitsProcessor implementing exact HF no_repeat_ngram_size.

    Enable per request via ``SamplingParams(..., extra_args={"no_repeat_ngram_size": 6})``
    and pass ``logits_processors=["tools.vllm_ngram_lp:VllmV1NoRepeatNGramLogitsProcessor"]``
    when constructing ``vllm.LLM(...)``.
    """

    @classmethod
    def validate_params(cls, params: Any) -> None:
        extra = getattr(params, "extra_args", None)
        if isinstance(extra, dict) and "no_repeat_ngram_size" in extra:
            val = extra["no_repeat_ngram_size"]
            if val is not None and (not isinstance(val, int) or val < 0):
                raise ValueError(f"no_repeat_ngram_size must be a non-negative int, got {val!r}")

    def __init__(self, vllm_config: Any, device: torch.device, is_pin_memory: bool):
        self.device = device
        self.req_states: Dict[int, _IncrementalNGramState] = {}

    def is_argmax_invariant(self) -> bool:
        return False

    def update_state(self, batch_update: Optional[BatchUpdate]) -> None:
        if not batch_update:
            return
        # Order mandated by vLLM V1 spec: removed -> added -> moved
        for index in batch_update.removed:
            self.req_states.pop(index, None)

        for entry in batch_update.added:
            # vLLM V1 added tuple is (index, params, prompt_tok_ids, output_tok_ids)
            index, params, prompt_tok_ids, output_tok_ids = entry[:4]
            ngram_size = _get_int_arg(getattr(params, "extra_args", None), "no_repeat_ngram_size")
            if ngram_size > 0:
                self.req_states[index] = _IncrementalNGramState(
                    ngram_size, prompt_tok_ids or (), output_tok_ids
                )
            else:
                self.req_states.pop(index, None)

        for a_index, b_index, direct in batch_update.moved:
            a_state = self.req_states.pop(a_index, None)
            b_state = self.req_states.pop(b_index, None)
            if a_state is not None:
                self.req_states[b_index] = a_state
            if MoveDirectionality is not None and direct == MoveDirectionality.SWAP and b_state is not None:
                self.req_states[a_index] = b_state

    def apply(self, logits: torch.Tensor) -> torch.Tensor:
        if not self.req_states:
            return logits
        rows: List[int] = []
        cols: List[int] = []
        num_rows = logits.size(0)
        vocab_size = logits.size(1)
        for index, state in self.req_states.items():
            if index >= num_rows:
                continue
            banned = state.banned_next_tokens()
            if banned:
                for tok in banned:
                    if 0 <= tok < vocab_size:
                        rows.append(index)
                        cols.append(tok)
        if rows:
            row_t = torch.tensor(rows, dtype=torch.long, device=logits.device)
            col_t = torch.tensor(cols, dtype=torch.long, device=logits.device)
            logits[row_t, col_t] = -float("inf")
        return logits


class FastHFNoRepeatNGramLogitsProcessor:
    """Drop-in incremental O(1)-per-step replacement for HF NoRepeatNGramLogitsProcessor.

    Unlike transformers' built-in processor which converts the entire ``input_ids`` tensor
    to Python lists and rebuilds all n-grams from scratch every decode step (O(B * T^2)),
    this processor seeds once on the prompt and only reads the single latest token column
    per step (1 tiny D2H copy of length B) and performs 1 vectorized GPU mask op.
    """

    def __init__(self, ngram_size: int, pad_token_id: Optional[int] = None):
        self.ngram_size = int(ngram_size)
        self.pad_token_id = pad_token_id
        self._states: Optional[List[_IncrementalNGramState]] = None
        self._out_buffers: Optional[List[List[int]]] = None

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        if self.ngram_size <= 0:
            return scores
        bsz, seq_len = input_ids.shape
        if self._states is None or len(self._states) != bsz:
            # First step: seed from prompt tokens (trim left padding if pad_token_id matches HF behavior).
            # Note: HF NoRepeatNGramLogitsProcessor scans raw input_ids including any leading pads,
            # so we match raw input_ids directly for bit-for-bit parity.
            ids_cpu = input_ids.detach().cpu().tolist()
            self._out_buffers = [[] for _ in range(bsz)]
            self._states = [
                _IncrementalNGramState(self.ngram_size, ids_cpu[i], self._out_buffers[i])
                for i in range(bsz)
            ]
        else:
            # Subsequent steps: read only the single newly generated token per row.
            last_tokens = input_ids[:, -1].detach().cpu().tolist()
            assert self._out_buffers is not None
            for i, tok in enumerate(last_tokens):
                self._out_buffers[i].append(tok)

        rows: List[int] = []
        cols: List[int] = []
        vocab_size = scores.size(1)
        for i, state in enumerate(self._states):
            banned = state.banned_next_tokens()
            if banned:
                for tok in banned:
                    if 0 <= tok < vocab_size:
                        rows.append(i)
                        cols.append(tok)
        if rows:
            row_t = torch.tensor(rows, dtype=torch.long, device=scores.device)
            col_t = torch.tensor(cols, dtype=torch.long, device=scores.device)
            scores[row_t, col_t] = -float("inf")
        return scores
