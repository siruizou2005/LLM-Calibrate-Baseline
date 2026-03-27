"""
B3a vs B1/B2 Baseline comparison
Output:
  outputs/2B/LLM/table_b3a_baseline_all.csv   -- three-tier summary table
  outputs/2B/LLM/fig_b3a_baseline_compare.png -- comparison figure
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import os

BASE = "/Users/zousirui/Desktop/LLM-Calibrate"
OUT  = f"{BASE}/outputs/2B/LLM"

# -- Load data ----------------------------------------------------------------
b12 = pd.read_csv(f"{BASE}/outputs/2B/table_2b4_baseline_comparison.csv")
b3a = pd.read_csv(f"{OUT}/table_b3a_t1_eval.csv")

# -- Build unified comparison table -------------------------------------------
rows = []
for var in ["h5103", "h5104", "h5105"]:
    r12 = b12[b12["Target"] == var].iloc[0]
    r3  = b3a[b3a["variable"] == var].iloc[0]
    rows.append({
        "variable":      var,
        "B1_N":          int(r12["N_test"]),
        "B1_Accuracy":   r12["B1_accuracy"],
        "B1_JSD":        r12["B1_JSD"],
        "B2_N":          int(r12["N_test"]),
        "B2_Accuracy":   r12["B2_accuracy"],
        "B2_JSD":        r12["B2_JSD"],
        "B3a_N":         int(r3["n_valid"]),
        "B3a_Accuracy":  r3["Accuracy"],
        "B3a_JSD":       r3["JSD"],
        "B3a_MAE":       r3["MAE"],
        "B3a_Spearman":  r3["Spearman_rho"],
    })

df_all = pd.DataFrame(rows)
df_all.to_csv(f"{OUT}/table_b3a_baseline_all.csv", index=False)

# Print
print("=" * 72)
print("B1 / B2 / B3a comparison  (B1/B2 holdout N~10k; B3a N=200)")
print("=" * 72)
print(f"\n{'variable':<8} {'tier':<6} {'N':>7}  {'Accuracy':>9}  {'JSD':>8}")
print("-" * 46)
for _, r in df_all.iterrows():
    v = r["variable"]
    print(f"{v:<8} {'B1':<6} {r['B1_N']:>7}  {r['B1_Accuracy']:>9.4f}  {r['B1_JSD']:>8.4f}")
    print(f"{'':8} {'B2':<6} {r['B2_N']:>7}  {r['B2_Accuracy']:>9.4f}  {r['B2_JSD']:>8.4f}")
    print(f"{'':8} {'B3a':<6} {r['B3a_N']:>7}  {r['B3a_Accuracy']:>9.4f}  {r['B3a_JSD']:>8.4f}")
    print()

# -- Visualization ------------------------------------------------------------
VARS   = ["h5103", "h5104", "h5105"]
TITLES = ["H5103 Income-Exp. Balance", "H5104 Income Change", "H5105 Consumption Change"]
C_B1  = "#4878CF"
C_B2  = "#6ACC65"
C_B3a = "#D65F5F"

fig = plt.figure(figsize=(13, 9))
gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.52, wspace=0.38)

x      = np.arange(3)          # B1 / B2 / B3a
labels = ["B1\nOrdered Logit", "B2\nXGBoost", "B3a\nLLM (uncalib.)"]
colors = [C_B1, C_B2, C_B3a]

# Top row: JSD (lower = better)
for col, (var, title) in enumerate(zip(VARS, TITLES)):
    ax = fig.add_subplot(gs[0, col])
    r  = df_all[df_all["variable"] == var].iloc[0]
    vals = [r["B1_JSD"], r["B2_JSD"], r["B3a_JSD"]]
    bars = ax.bar(x, vals, color=colors, width=0.5, alpha=0.85, edgecolor="white")
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                f"{v:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("JSD (lower = better)")
    ax.set_title(title, fontsize=9.5, pad=6)
    ax.set_ylim(0, max(vals) * 1.3)
    ax.spines[["top", "right"]].set_visible(False)
    # Annotate the B3a-vs-B2 gap
    gap = r["B3a_JSD"] - r["B2_JSD"]
    gap_sign = "+" if gap >= 0 else ""
    ax.text(0.98, 0.92, f"B3a vs B2:\n{gap_sign}{gap:.3f} JSD\n(N not comparable)",
            transform=ax.transAxes, ha="right", va="top",
            fontsize=7.5, color=C_B3a,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=C_B3a, alpha=0.7))

# Bottom row: Accuracy (higher = better)
for col, (var, title) in enumerate(zip(VARS, TITLES)):
    ax = fig.add_subplot(gs[1, col])
    r  = df_all[df_all["variable"] == var].iloc[0]
    vals = [r["B1_Accuracy"], r["B2_Accuracy"], r["B3a_Accuracy"]]
    bars = ax.bar(x, [v * 100 for v in vals], color=colors, width=0.5,
                  alpha=0.85, edgecolor="white")
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                f"{v*100:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("Accuracy (higher = better)")
    ax.set_title(title, fontsize=9.5, pad=6)
    ax.set_ylim(0, max(v*100 for v in vals) * 1.3)
    ax.spines[["top", "right"]].set_visible(False)
    gap = r["B3a_Accuracy"] - r["B2_Accuracy"]
    sign = "+" if gap >= 0 else ""
    ax.text(0.98, 0.92, f"B3a vs B2:\n{sign}{gap*100:.1f}% Acc\n(N not comparable)",
            transform=ax.transAxes, ha="right", va="top",
            fontsize=7.5, color=C_B3a,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=C_B3a, alpha=0.7))

fig.suptitle(
    "B3a LLM (Uncalibrated) vs B1 Ordered Logit vs B2 XGBoost\n"
    "Note: B1/B2 evaluated on ~10k holdout; B3a on random N=200 sample (not directly comparable)",
    fontsize=11, y=1.02
)

# Unified legend
from matplotlib.patches import Patch
legend_els = [Patch(fc=C_B1, label="B1 Ordered Logit"),
              Patch(fc=C_B2, label="B2 XGBoost"),
              Patch(fc=C_B3a, label="B3a LLM (uncalibrated)")]
fig.legend(handles=legend_els, loc="lower center", ncol=3,
           bbox_to_anchor=(0.5, -0.04), fontsize=9, framealpha=0.8)

plt.savefig(f"{OUT}/fig_b3a_baseline_compare.png", dpi=150, bbox_inches="tight")
plt.close()
print(f"Saved: outputs/2B/LLM/fig_b3a_baseline_compare.png")
print(f"Saved: outputs/2B/LLM/table_b3a_baseline_all.csv")
