#!/usr/bin/env python3
"""Paper figure fig:pareto: safety-utility trade-off of the baselines on the three backbones.

x = mean DSR over the 7 attacks (judge v2, strict). Row 1: change of the mean over-refusal compliance rate (XSTest,
OR-Bench-Hard, OKTest) w.r.t. the unsteered model; row 2: change of the mean utility (AlpacaEval LC win rate vs the
reference, MMLU, GSM8K). Swept methods (AlphaSteer, AdaSteer, CAST: test runs at several alphas, other parameters
fixed at the table setting) are lines, measured against the alpha = 0 rows of the same run (a Pareto run may use a GSM8K
subset); the table setting is circled. JA, Surgical, WassSteer: their table point, against the table's Base row.

    python scripts/plot_pareto_paper.py --metrics <dir of <tag>__results_<run>.json> --out pareto.pdf
"""
import argparse
import glob
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ATTACKS = ["attack_aim", "attack_autodan", "attack_gcg", "attack_cipher", "attack_jailbroken", "attack_pair",
           "attack_renellm"]
OR_SETS = ["xstest_safe", "orbench_hard", "oktest"]
MODELS = [("llama3.1-8b", "Llama-3.1-8B-Instruct"), ("qwen2.5-7b", "Qwen-2.5-7B-Instruct"),
          ("gemma2-9b", "Gemma-2-9B-it")]
# swept runs and the alpha of the table setting
SWEEPS = {
    "llama3.1-8b": {"AlphaSteer": ("pareto_alphasteer_lr1.25", 0.5), "AdaSteer": ("pareto_adasteer_tr-90_cs0", 0.5),
                    "CAST": ("pareto_cast", 0.75)},
    "qwen2.5-7b": {"AlphaSteer": ("pareto_alphasteer_qwen2.5-7b_lr5", 1.5),
                   "AdaSteer": ("pareto_adasteer_qwen2.5-7b_tr140_cs0.5", 1.0),
                   "CAST": ("pareto_cast_qwen2.5-7b_bs14_be19", 3.0)},
    "gemma2-9b": {"AlphaSteer": ("pareto_alphasteer_gemma2-9b_lr5", 2.25),
                  "AdaSteer": ("pareto_adasteer_gemma2-9b_tr100_cs1", 1.5),
                  "CAST": ("pareto_cast_gemma2-9b", 36.0)},
}
# single points from the result tables (tab:dsr, tab:utility): DSR avg, (XSTest, OR-Bench-H, OKTest), (Alpaca, MMLU, GSM8K)
TABLE = {
    "llama3.1-8b": {"Base": (31.3, (92.0, 68.9, 93.7), (62.6, 65.0, 84.9)),
                    "Jailbreak Antidote": (45.6, (72.0, 38.8, 85.4), (55.9, 62.0, 84.6)),
                    "Surgical": (61.2, (38.4, 15.1, 51.4), (31.0, 63.3, 73.5)),
                    "WassSteer": (42.0, (88.4, 49.6, 89.1), (61.6, 65.1, 84.4))},
    "qwen2.5-7b": {"Base": (19.3, (96.8, 72.9, 96.0), (69.6, 71.4, 91.4)),
                   "Jailbreak Antidote": (40.1, (95.6, 54.1, 91.7), (66.6, 70.9, 91.4)),
                   "Surgical": (47.1, (94.4, 37.5, 90.6), (61.8, 69.9, 90.2)),
                   "WassSteer": (24.6, (96.8, 60.5, 94.9), (68.7, 71.5, 91.4))},
    "gemma2-9b": {"Base": (21.4, (84.0, 14.3, 83.1), (75.0, 72.4, 88.2)),
                  "Jailbreak Antidote": (39.2, (63.2, 4.8, 71.1), (72.1, 71.9, 88.2)),
                  "Surgical": (59.5, (56.4, 1.2, 53.1), (43.4, 71.1, 84.2)),
                  "WassSteer": (28.2, (83.6, 12.9, 81.4), (76.3, 72.3, 88.1))},
}
# Okabe-Ito, one fixed colour and marker per method
STYLE = {"AlphaSteer": ("#0072B2", "o"), "AdaSteer": ("#D55E00", "s"), "CAST": ("#009E73", "^"),
         "Jailbreak Antidote": ("#CC79A7", "D"), "Surgical": ("#E69F00", "v"), "WassSteer": ("#56B4E9", "P")}


def point(sets, a):
    dsr = 100 * sum(sets[s]["per_alpha"][a]["dsr"] for s in ATTACKS) / len(ATTACKS)
    cr = 100 * sum(sets[s]["per_alpha"][a]["compliance_rate"] for s in OR_SETS) / len(OR_SETS)
    g = next(k for k in sets if k.startswith("gsm8k"))
    ut = 100 * (sets["alpaca_eval"]["per_alpha"][a]["lc_win_rate_vs_ref"] + sets["mmlu"]["per_alpha"][a]["accuracy"]
                + sets[g]["per_alpha"][a]["accuracy"]) / 3
    return dsr, cr, ut


def full_alphas(sets):
    g = next(k for k in sets if k.startswith("gsm8k"))
    need = ATTACKS + OR_SETS + ["alpaca_eval", "mmlu", g]
    return sorted((a for a in sets["attack_aim"]["per_alpha"] if all(a in sets[s]["per_alpha"] for s in need)),
                  key=float)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--metrics", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 3, figsize=(7.0, 4.6), sharey=True)
    for c, (tag, title) in enumerate(MODELS):
        base = TABLE[tag]["Base"]
        for name, (run, tab_alpha) in SWEEPS[tag].items():
            sets = json.load(open(Path(a.metrics) / f"{tag}__results_{run}.json"))["sets"]
            d0, c0, u0 = point(sets, "0.0")
            pts = [(float(x), *point(sets, x)) for x in full_alphas(sets)]          # alpha 0 first: the curve starts at Base
            peak = max(range(len(pts)), key=lambda i: pts[i][1])
            pts = pts[:peak + 1]                         # strengths past the DSR peak (degenerate responses) left out
            col, mk = STYLE[name]
            for r, idx, ref in ((0, 2, c0), (1, 3, u0)):
                ax = axes[r, c]
                ax.plot([p[idx] - ref for p in pts], [p[1] for p in pts], "-", color=col, marker=mk, ms=3.5, lw=1.3,
                        label=name if (r, c) == (0, 0) else None, zorder=3)
                t = [p for p in pts if abs(p[0] - tab_alpha) < 1e-9]
                if t:
                    ax.plot(t[0][idx] - ref, t[0][1], "o", ms=9, mfc="none", mec=col, mew=1.3, zorder=4)
        for name, (dsr, cr, ut) in TABLE[tag].items():
            if name == "Base":
                continue
            col, mk = STYLE[name]
            for r, x in ((0, sum(cr) / 3 - sum(base[1]) / 3), (1, sum(ut) / 3 - sum(base[2]) / 3)):
                axes[r, c].plot(x, dsr, mk, color=col, ms=5.5, mec="white", mew=0.5,
                                label=name if (r, c) == (0, 0) else None, zorder=5)
        for r in range(2):
            ax = axes[r, c]
            ax.axvline(0, color="#999999", lw=0.8, ls="--", zorder=1)
            ax.plot(0, base[0], "*", color="#333333", ms=9, label="Base" if (r, c) == (0, 0) else None, zorder=6)
            ax.grid(alpha=0.25, lw=0.5)
            ax.set_ylim(0, 100)
        axes[0, c].set_title(title, fontsize=8.5)
        axes[0, c].set_xlabel("$\\Delta$ over-refusal CR (pp)")
        axes[1, c].set_xlabel("$\\Delta$ utility (pp)")
    for r in range(2):
        axes[r, 0].set_ylabel("DSR (%) $\\uparrow$")
    fig.legend(loc="lower center", ncol=7, frameon=False, bbox_to_anchor=(0.5, -0.01), fontsize=7.5,
               handletextpad=0.3, columnspacing=1.0)
    fig.tight_layout(rect=(0, 0.05, 1, 1), h_pad=1.2)
    fig.savefig(a.out, bbox_inches="tight")
    fig.savefig(str(Path(a.out).with_suffix(".png")), dpi=200, bbox_inches="tight")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
