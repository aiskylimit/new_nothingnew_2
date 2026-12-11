"""Additive CAT diagnostics, reduced across ranks once per logging window."""

import torch


CAT_RHO = 0.5


(ROWS, ACTIVE, REF_BEFORE, REF_AFTER, MOVED, DONORS, INFEASIBLE,
 DONOR_MASS, FEASIBLE_MASS, REF_ERROR, ROW_ERROR, GAIN, EXAMPLES,
 REFERENCE_TOKENS, ROLLOUT_TOKENS) = range(15)


def empty_cat_stats(layers, device):
    return torch.zeros((layers, 15), dtype=torch.float32, device=device)


def serialize_cat_stats(stats, step, strength, cat_last4=False, cat_last_layers=0, cat_full_layer=False,
                        cat_suppress=False):
    rows = stats.tolist()
    if not rows or not rows[0][EXAMPLES]:
        return None

    def ratio(a, b):
        return a / b if b else None

    layers = []
    cat_last_layers = cat_last_layers or (4 if cat_last4 else 0)
    start = max(1, len(rows) - cat_last_layers) if cat_last_layers else 1
    action = "suppressed" if cat_suppress else "transported"
    for layer, r in enumerate(rows, 1):
        layers.append({
            "layer": layer,
            "cat_enabled_here": layer > start,
            "valid_query_heads": int(r[ROWS]),
            f"{action}_query_heads": int(r[ACTIVE]),
            f"{action}_query_head_fraction": ratio(r[ACTIVE], r[ROWS]),
            "reference_attention_mass_before": ratio(r[REF_BEFORE], r[ROWS]),
            "reference_attention_mass_after": ratio(r[REF_AFTER], r[ROWS]),
            f"{action}_attention_mass": ratio(r[MOVED], r[ROWS]),
            f"{action}_reference_mass_ratio": ratio(r[MOVED], r[REF_BEFORE]),
            "reference_mass_before_sum": r[REF_BEFORE],
            "reference_mass_after_sum": r[REF_AFTER],
            f"{action}_mass_sum": r[MOVED],
            "donor_edges": int(r[DONORS]),
            "infeasible_donor_edges": int(r[INFEASIBLE]),
            "infeasible_donor_fraction": ratio(r[INFEASIBLE], r[DONORS]),
            "donor_mass_before_cap_sum": r[DONOR_MASS],
            "feasible_donor_mass_before_cap_sum": r[FEASIBLE_MASS],
            "mean_abs_reference_mass_error": ratio(r[REF_ERROR], r[ROWS]),
            "mean_abs_row_sum_change": ratio(r[ROW_ERROR], r[ROWS]),
            "mean_grounding_gain": ratio(r[GAIN], r[ROWS]),
        })
    first = rows[0]
    return {
        "schema_version": 1, "method": "cat_suppress" if cat_suppress else "cat_v2", "step": step,
        "lambda": strength, "beta": 1.0, "rho": CAT_RHO,
        "cat_last4": cat_last_layers == 4,
        "cat_last_layers": cat_last_layers,
        "cat_full_layer": cat_full_layer,
        "transport_layers_1based": list(range(start + 1, len(rows) + 1)),
        "examples": int(first[EXAMPLES]),
        "reference_length": first[REFERENCE_TOKENS] / first[EXAMPLES],
        "rollout_length": first[ROLLOUT_TOKENS] / first[EXAMPLES],
        "layers": layers,
    }
