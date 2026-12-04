"""Mergeable per-layer FAI telemetry shared across training ranks."""

import math

import torch


TUNE_LAMBDAS = (0.5, 1, 2, 5, 10, 20, 50)
# Shared log-spaced bins, with exact boundaries for the tuning grid.
EDGES = tuple(sorted({0.0, *TUNE_LAMBDAS, *(2 ** (i / 4) for i in range(-80, 65))}))
N_BINS = len(EDGES) + 1
HISTOGRAMS = ("self_attention", "threshold", "candidate_score")

(
    BLOCKED, REMOVED_MASS, REFERENCE, QUERY_HEADS, REFERENCE_MASS,
    ANSWER_BLOCKED, ANSWER, REASONING_BLOCKED, REASONING, EXAMPLES,
    BOXED_EXAMPLES, ROLLOUT,
) = range(12)
N_COUNTS = 12


def empty_stats(layers, device):
    return torch.zeros((layers, N_COUNTS + len(HISTOGRAMS) * N_BINS), dtype=torch.float32, device=device)


def add_histogram(row, index, values, valid, edges):
    bins = torch.bucketize(values.flatten(), edges, right=False)
    begin = N_COUNTS + index * N_BINS
    row[begin : begin + N_BINS].scatter_add_(0, bins, valid.flatten().float())


def _ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def _quantiles(counts):
    total = sum(counts)
    if not total:
        return None
    result = {}
    for percentile in (10, 25, 50, 75, 90, 95, 99):
        rank = math.ceil(percentile * total / 100)
        cumulative = 0
        for index, count in enumerate(counts):
            cumulative += count
            if cumulative >= rank:
                result[f"p{percentile}"] = EDGES[min(index, len(EDGES) - 1)]
                break
    return result


def serialize_stats(stats, step, strength, fai_last4=False):
    rows = stats.tolist()
    if not rows or not rows[0][EXAMPLES]:
        return None
    layers = []
    mask_start = max(1, len(rows) - 4) if fai_last4 else 1
    for layer, row in enumerate(rows, start=1):
        entry = {
            "layer": layer,
            "fai_enabled_here": layer > mask_start,
            "blocked_tokens": int(row[BLOCKED]),
            "reference_tokens": int(row[REFERENCE]),
            "blocked_fraction": _ratio(row[BLOCKED], row[REFERENCE]),
            "valid_query_heads": int(row[QUERY_HEADS]),
            "reference_attention_mass_sum": row[REFERENCE_MASS],
            "removed_attention_mass_sum": row[REMOVED_MASS],
            "reference_attention_mass": _ratio(row[REFERENCE_MASS], row[QUERY_HEADS]),
            "removed_attention_mass": _ratio(row[REMOVED_MASS], row[QUERY_HEADS]),
            "removed_reference_mass_ratio": _ratio(row[REMOVED_MASS], row[REFERENCE_MASS]),
            "final_answer_tokens": int(row[ANSWER]),
            "final_answer_blocked_tokens": int(row[ANSWER_BLOCKED]),
            "final_answer_blocked_fraction": _ratio(row[ANSWER_BLOCKED], row[ANSWER]),
            "reasoning_tokens": int(row[REASONING]),
            "reasoning_blocked_tokens": int(row[REASONING_BLOCKED]),
            "reasoning_blocked_fraction": _ratio(row[REASONING_BLOCKED], row[REASONING]),
        }
        for index, name in enumerate(HISTOGRAMS):
            start = N_COUNTS + index * N_BINS
            counts = row[start : start + N_BINS]
            entry[f"{name}_quantiles"] = _quantiles(counts)
        # These are candidates identified *in* this layer for the next layer,
        # using this run's current hidden states, not a counterfactual forward.
        entry["candidate_fraction_by_lambda"] = {
            str(value): _ratio(sum(counts[EDGES.index(value) + 1 :]), row[REFERENCE])
            for value in TUNE_LAMBDAS
        }
        layers.append(entry)
    first = rows[0]
    return {
        "schema_version": 2,
        "step": step,
        "lambda": strength,
        "fai_last4": fai_last4,
        "mask_layers_1based": list(range(mask_start + 1, len(rows) + 1)),
        "examples": int(first[EXAMPLES]),
        "boxed_answer_examples": int(first[BOXED_EXAMPLES]),
        "reference_length": first[REFERENCE] / first[EXAMPLES],
        "rollout_length": first[ROLLOUT] / first[EXAMPLES],
        "layers": layers,
    }
