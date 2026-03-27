"""
B3a full-tier comparison: Task2 + Task3 vs B0/B1/B2
Output:
  outputs/2B/LLM/fig_b3a_full_compare.png    -- full comparison figure (2 rows x 3 cols)
  outputs/2B/LLM/table_b3a_full_compare.csv  -- all-tier summary table
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Patch
import os

BASE = "/Users/zousirui/Desktop/Berkeley/暑研/LLM-Calibrate"
OUT  = f"{BASE}/outputs/2B/LLM_500"

# -- Colors -------------------------------------------------------------------
C = {
    "B0":     "#2C7BB6",    # True data (dark blue)
    "B1":     "#4878CF",    # Ordered Logit (blue)
    "B2":     "#6ACC65",    # XGBoost (green)
    "B3a":    "#D65F5F",    # LLM Task1 uncalibrated (red)
    "B3a_T3": "#E8A838",    # LLM Task3 with income (orange)
}

# -- 1. Load all results ------------------------------------------------------
b12   = pd.read_csv(f"{BASE}/outputs/2B/table_2b4_baseline_comparison.csv")
t1    = pd.read_csv(f"{OUT}/table_b3a_t1_eval.csv")
t3    = pd.read_csv(f"{OUT}/table_b3a_t3_eval.csv")
t2    = pd.read_csv(f"{OUT}/table_b3a_t2_eval.csv")
t1pred = pd.read_csv(f"{OUT}/b3a_t1_predictions.csv")
sample = pd.read_csv(f"{OUT}/b3a_sample_500.csv")

# -- 2. Summary table: h5103 / h5104 / h5105 ---------------------------------
rows = []
for var in ["h5103", "h5104", "h5105"]:
    r12 = b12[b12["Target"] == var].iloc[0]
    rt1 = t1[t1["variable"] == var].iloc[0]
    row = {
        "Variable": var,
        "B1_N": int(r12["N_test"]), "B1_Acc": r12["B1_accuracy"], "B1_JSD": r12["B1_JSD"],
        "B2_N": int(r12["N_test"]), "B2_Acc": r12["B2_accuracy"], "B2_JSD": r12["B2_JSD"],
        "B3aT1_N": int(rt1["n_valid"]), "B3aT1_Acc": rt1["Accuracy"], "B3aT1_JSD": rt1["JSD"],
        "B3aT1_MAE": rt1["MAE"], "B3aT1_Spearman": rt1["Spearman_rho"],
    }
    if var == "h5105":
        rt3_task = t3[t3["tag"] == "Task3 (income known)"].iloc[0]
        row["B3aT3_N"]   = int(rt3_task["n"])
        row["B3aT3_Acc"] = rt3_task["Accuracy"]
        row["B3aT3_JSD"] = rt3_task["JSD"]
        row["B3aT3_MAE"] = rt3_task["MAE"]
        row["B3aT3_Spearman"] = rt3_task["Spearman"]
    rows.append(row)

df_compare = pd.DataFrame(rows)
df_compare.to_csv(f"{OUT}/table_b3a_full_compare.csv", index=False)

# -- 3. Print summary ---------------------------------------------------------
print("=" * 78)
print("B3a Full-tier comparison (Task1 / Task2 / Task3)")
print("=" * 78)

print("\n[Perception variable prediction: h5103 / h5104 / h5105]")
print(f"  Note: B1/B2 evaluated on ~10k holdout; B3a on random N=200 (not directly comparable)")
print(f"\n{'variable':<8} {'tier':<18} {'N':>7}  {'Accuracy':>9}  {'JSD':>8}")
print("-" * 58)
for _, r in df_compare.iterrows():
    v = r["Variable"]
    print(f"{v:<8} {'B1 Ordered Logit':<18} {r['B1_N']:>7}  {r['B1_Acc']:>9.4f}  {r['B1_JSD']:>8.4f}")
    print(f"{'':8} {'B2 XGBoost':<18} {r['B2_N']:>7}  {r['B2_Acc']:>9.4f}  {r['B2_JSD']:>8.4f}")
    print(f"{'':8} {'B3a LLM (Task1)':<18} {r['B3aT1_N']:>7}  {r['B3aT1_Acc']:>9.4f}  {r['B3aT1_JSD']:>8.4f}")
    if "B3aT3_Acc" in r and pd.notna(r.get("B3aT3_Acc")):
        print(f"{'':8} {'B3a LLM (Task3)':<18} {r['B3aT3_N']:>7}  {r['B3aT3_Acc']:>9.4f}  {r['B3aT3_JSD']:>8.4f}  <- +h5104")
    print()

print("\n[Consumption structure planning (Task2): no B1/B2 counterpart, compared to true data (B0)]")
print(f"\n{'category':<22} {'B0 true mean':>12}  {'B3a LLM mean':>12}  {'MAE(ppt)':>10}  {'JSD':>8}")
print("-" * 68)
for _, r in t2.iterrows():
    flag = " <- worst" if r["JSD"] == t2["JSD"].max() else ""
    print(f"{r['category']:<22} {r['true_mean_pct']:>12.1f}%  {r['pred_mean_pct']:>12.1f}%"
          f"  {r['MAE_ppt']:>10.2f}  {r['JSD']:>8.3f}{flag}")

print("\n[Task3 mechanism strength test: h5105 conditional prediction (given true h5104)]")
for _, r in t3[t3["tag"] != "Delta (T3 - T1, improvement)"].iterrows():
    print(f"  {r['tag']:<35} JSD={r['JSD']:.4f}  Acc={r['Accuracy']:.4f}  Spearman={r['Spearman']:.4f}")
delta = t3[t3["tag"].str.startswith("Delta")].iloc[0]
print(f"  Improvement (T3-T1, positive=better):  dJSD={delta['JSD']:+.4f}  dAcc={delta['Accuracy']:+.4f}  "
      f"dSpearman={delta['Spearman']:+.4f}")

# -- 4. Visualization ---------------------------------------------------------
fig = plt.figure(figsize=(16, 11))
gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.50, wspace=0.38)

VARS   = ["h5103", "h5104", "h5105"]
VTITLE = ["H5103 Income-Expenditure Balance", "H5104 Income Change", "H5105 Consumption Change"]

# Top row: JSD comparison (three perception variables)
for col, (var, title) in enumerate(zip(VARS, VTITLE)):
    ax = fig.add_subplot(gs[0, col])
    r  = df_compare[df_compare["Variable"] == var].iloc[0]

    if var == "h5105":
        labels = ["B1\nOrdered\nLogit", "B2\nXGBoost", "B3a\nTask1\n(no income)", "B3a\nTask3\n(+income)"]
        vals   = [r["B1_JSD"], r["B2_JSD"], r["B3aT1_JSD"], r["B3aT3_JSD"]]
        colors = [C["B1"], C["B2"], C["B3a"], C["B3a_T3"]]
    else:
        labels = ["B1\nOrdered\nLogit", "B2\nXGBoost", "B3a\nTask1\n(no info)"]
        vals   = [r["B1_JSD"], r["B2_JSD"], r["B3aT1_JSD"]]
        colors = [C["B1"], C["B2"], C["B3a"]]

    x = np.arange(len(vals))
    bars = ax.bar(x, vals, color=colors, width=0.55, alpha=0.88, edgecolor="white", linewidth=0.8)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                f"{v:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=7.5)
    ax.set_ylabel("JSD  (lower = better)")
    ax.set_title(title, fontsize=9, pad=6)
    ax.set_ylim(0, max(vals) * 1.35)
    ax.spines[["top", "right"]].set_visible(False)

    # Annotate B3a vs B2 gap
    gap = r["B3aT1_JSD"] - r["B2_JSD"]
    ax.text(0.98, 0.95, f"B3a-T1 vs B2:\n+{gap:.3f}\n(N not comparable)",
            transform=ax.transAxes, ha="right", va="top", fontsize=7,
            color=C["B3a"], bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=C["B3a"], alpha=0.7))

# Bottom-left: Task2 mean consumption share comparison
ax_t2 = fig.add_subplot(gs[1, 0])
cats  = t2["category"].tolist()
x     = np.arange(len(cats))
w     = 0.35
ax_t2.bar(x - w/2, t2["true_mean_pct"], w, color=C["B0"],  alpha=0.85, label="B0 True (CHFS)")
ax_t2.bar(x + w/2, t2["pred_mean_pct"], w, color=C["B3a"], alpha=0.85, label="B3a LLM Task2")
ax_t2.set_xticks(x); ax_t2.set_xticklabels(cats, fontsize=7.5, rotation=20, ha="right")
ax_t2.set_ylabel("Mean share of consumption (%)")
ax_t2.set_title("Task2: Consumption Structure\n(B3a LLM vs True)", fontsize=9, pad=6)
ax_t2.legend(fontsize=8); ax_t2.spines[["top", "right"]].set_visible(False)
for xi, (tv, pv) in enumerate(zip(t2["true_mean_pct"], t2["pred_mean_pct"])):
    ax_t2.text(xi-w/2, tv+0.3, f"{tv:.1f}%", ha="center", va="bottom", fontsize=6.5, color=C["B0"])
    ax_t2.text(xi+w/2, pv+0.3, f"{pv:.1f}%", ha="center", va="bottom", fontsize=6.5, color=C["B3a"])

# Bottom-center: Task2 Engel curve
ax_eng = fig.add_subplot(gs[1, 1])
engel  = pd.read_csv(f"{OUT}/table_b3a_t2_engel.csv")
qs     = range(len(engel))
ax_eng.plot(qs, engel["true_food_pct"], "o-", color=C["B0"],  lw=2, ms=7, label="B0 True")
ax_eng.plot(qs, engel["pred_food_pct"], "s--", color=C["B3a"], lw=2, ms=7, label="B3a LLM")
ax_eng.set_xticks(qs); ax_eng.set_xticklabels(["Q1\n(lowest)","Q2","Q3","Q4","Q5\n(highest)"], fontsize=8)
ax_eng.set_ylabel("Food share of consumption (%)")
ax_eng.set_title("Task2: Engel Coefficient\nby Income Quintile", fontsize=9, pad=6)
ax_eng.legend(fontsize=8); ax_eng.spines[["top", "right"]].set_visible(False)
# Annotate the slope
slope_true = (engel["true_food_pct"].iloc[-1] - engel["true_food_pct"].iloc[0])
slope_pred = (engel["pred_food_pct"].iloc[-1] - engel["pred_food_pct"].iloc[0])
ax_eng.text(0.97, 0.97, f"Q1→Q5 slope\nTrue: {slope_true:+.1f}ppt\nLLM:  {slope_pred:+.1f}ppt",
            transform=ax_eng.transAxes, ha="right", va="top", fontsize=7.5,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="grey", alpha=0.8))

# Bottom-right: Task3 mechanism strength -- Acc and JSD four-tier comparison (h5105)
ax_t3 = fig.add_subplot(gs[1, 2])
r_h5105 = df_compare[df_compare["Variable"] == "h5105"].iloc[0]
rt3_row = t3[t3["tag"] == "Task3 (income known)"].iloc[0]

layer_labels = ["B1\nOrd.Logit", "B2\nXGBoost", "B3a\nTask1\n(no info)", "B3a\nTask3\n(+income)"]
jsd_vals = [r_h5105["B1_JSD"], r_h5105["B2_JSD"], r_h5105["B3aT1_JSD"], r_h5105["B3aT3_JSD"]]
acc_vals = [r_h5105["B1_Acc"], r_h5105["B2_Acc"], r_h5105["B3aT1_Acc"], r_h5105["B3aT3_Acc"]]
clrs = [C["B1"], C["B2"], C["B3a"], C["B3a_T3"]]

x2 = np.arange(4); w2 = 0.35
ax_t3b = ax_t3.twinx()
bars1 = ax_t3.bar(x2 - w2/2, jsd_vals,  w2, color=clrs, alpha=0.85, edgecolor="white")
bars2 = ax_t3b.bar(x2 + w2/2, [v*100 for v in acc_vals], w2,
                   color=clrs, alpha=0.45, edgecolor="white", hatch="//")
for bar, v in zip(bars1, jsd_vals):
    ax_t3.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.005,
               f"{v:.3f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
for bar, v in zip(bars2, acc_vals):
    ax_t3b.text(bar.get_x()+bar.get_width()/2, v*100+0.5,
                f"{v*100:.1f}%", ha="center", va="bottom", fontsize=7.5)
ax_t3.set_xticks(x2); ax_t3.set_xticklabels(layer_labels, fontsize=7.5)
ax_t3.set_ylabel("JSD (solid bars, lower = better)", fontsize=8)
ax_t3b.set_ylabel("Accuracy % (hatched bars, higher = better)", fontsize=8)
ax_t3.set_title("H5105: Full Layer Comparison\n(Task3 adds income info)", fontsize=9, pad=6)
ax_t3.set_ylim(0, max(jsd_vals)*1.5); ax_t3b.set_ylim(0, 80)
ax_t3.spines[["top"]].set_visible(False)

fig.suptitle(
    "B3a LLM (Uncalibrated) — Full Comparison: Task1 / Task2 / Task3  vs  B0 / B1 / B2\n"
    "Model: gemini-3-flash-preview  |  Sample N=200",
    fontsize=11, y=1.02
)

legend_els = [
    Patch(fc=C["B0"],    label="B0  True data (CHFS)"),
    Patch(fc=C["B1"],    label="B1  Ordered Logit (~10k holdout)"),
    Patch(fc=C["B2"],    label="B2  XGBoost (~10k holdout)"),
    Patch(fc=C["B3a"],   label="B3a LLM Task1 – demographics only (N=200)"),
    Patch(fc=C["B3a_T3"],label="B3a LLM Task3 – demographics + income change (N=200)"),
]
fig.legend(handles=legend_els, loc="lower center", ncol=3,
           bbox_to_anchor=(0.5, -0.06), fontsize=8.5, framealpha=0.9)

plt.savefig(f"{OUT}/fig_b3a_full_compare.png", dpi=150, bbox_inches="tight")
plt.close()
print(f"\nSaved: outputs/2B/LLM/fig_b3a_full_compare.png")
print(f"Saved: outputs/2B/LLM/table_b3a_full_compare.csv")
