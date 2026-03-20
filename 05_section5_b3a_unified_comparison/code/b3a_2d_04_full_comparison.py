"""
2D B3a Full Comparison: B1 (Ordered Logit) vs B2 (XGBoost) vs B3a (LLM uncalibrated)

Evaluation dimensions:
  (1) Distribution fit  -- JSD (lower is better)
  (2) Classification    -- Accuracy
  (3) Direction test    -- treatment effect Delta sign accuracy (B3a unique)
  (4) Consumption       -- Task2 direction accuracy

Output files:
  outputs/2D/LLM/table_b3a_2d_full_comparison.csv
  outputs/2D/LLM/fig_b3a_2d_full_comparison.png
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import os, warnings
warnings.filterwarnings("ignore")

BASE = "/Users/zousirui/Desktop/LLM-Calibrate"
OUT  = f"{BASE}/outputs/2D/LLM"
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({"font.family":"DejaVu Sans","axes.titlesize":10,
                     "axes.labelsize":9,"xtick.labelsize":8,"ytick.labelsize":8})

# -- 1. Load data -------------------------------------------------------------
b3_jsd  = pd.read_csv(f"{OUT}/table_b3a_2d_t1_jsd.csv")
b3_dir  = pd.read_csv(f"{OUT}/table_b3a_2d_direction.csv")
b3_t2   = pd.read_csv(f"{OUT}/table_b3a_2d_t2_direction.csv")
if "baseline_comparable" in b3_jsd.columns and not b3_jsd["baseline_comparable"].fillna(False).all():
    raise ValueError(
        "Current B3a outputs are marked as baseline-incomparable. "
        "Regenerate the B1/B2 baseline on the same shock-year window before running full comparison."
    )
b12  = pd.read_csv(f"{BASE}/outputs/2D/baseline/table_2d_baseline_comparison.csv")

SHOCKS   = ["disaster","manmade","illness","econ"]
TARGETS  = ["h5103","h5104","h5105"]
TARGET_LABELS = {"h5103":"Income-expense balance",
                 "h5104":"Perceived income change",
                 "h5105":"Perceived consumption change"}
SHOCK_LABELS  = {"disaster":"Natural disaster","manmade":"Man-made shock",
                 "illness":"Serious illness","econ":"Economic deterioration"}

# -- 2. JSD + Accuracy summary table -----------------------------------------
print("=== JSD comparison (shock group x target variable) ===")
print(f"{'Shock':<12} {'Target':<8} {'B1_JSD':>8} {'B2_JSD':>8} {'B3a_JSD':>9} {'B1_Acc':>8} {'B2_Acc':>8} {'B3a_Acc':>9}")
print("-"*75)

rows = []
for shock in SHOCKS:
    for tgt in TARGETS:
        b12_row = b12[(b12["shock"]==shock) & (b12["target"]==tgt)]
        if len(b12_row) == 0:
            continue
        b1_jsd = b12_row["B1_JSD"].values[0]
        b2_jsd = b12_row["B2_JSD"].values[0]
        b1_acc = b12_row["B1_accuracy"].values[0]
        b2_acc = b12_row["B2_accuracy"].values[0]
        b3_row = b3_jsd[(b3_jsd["variable"]==tgt) & (b3_jsd["shock_group"]==shock)]
        b3a_jsd = b3_row["B3a_JSD"].values[0] if len(b3_row) else np.nan
        b3a_acc = b3_row["B3a_Acc"].values[0] if len(b3_row) else np.nan
        n_b3a   = b3_row["n"].values[0] if len(b3_row) else np.nan

        print(f"  {shock:<12} {tgt:<8} {b1_jsd:>8.4f} {b2_jsd:>8.4f} {b3a_jsd:>9.4f} "
              f"{b1_acc:>8.4f} {b2_acc:>8.4f} {b3a_acc:>9.4f}")
        rows.append({"shock":shock,"target":tgt,"n_b3a":n_b3a,
                     "B1_JSD":round(b1_jsd,4),"B2_JSD":round(b2_jsd,4),"B3a_JSD":round(b3a_jsd,4),
                     "B1_Acc":round(b1_acc,4),"B2_Acc":round(b2_acc,4),"B3a_Acc":round(b3a_acc,4)})

comp_df = pd.DataFrame(rows)

# Average metrics across all groups
print("\n=== Average metrics ===")
for col in ["B1_JSD","B2_JSD","B3a_JSD","B1_Acc","B2_Acc","B3a_Acc"]:
    print(f"  {col}: {comp_df[col].mean():.4f}")

# -- 3. Direction test summary (B3a unique, B1/B2 do not have this) -----------
print("\n=== Task1 direction test (B3a) ===")
n_correct = b3_dir["direction_correct"].sum()
n_total   = len(b3_dir)
print(f"  Overall: {n_correct}/{n_total} = {n_correct/n_total*100:.1f}%")
for tgt in TARGETS:
    sub = b3_dir[b3_dir["variable"]==tgt]
    nc = sub["direction_correct"].sum()
    print(f"  {tgt}: {nc}/{len(sub)} = {nc/len(sub)*100:.0f}%")

print("\n=== Task2 consumption structure direction test (B3a) ===")
nc2 = b3_t2["direction_correct"].sum()
nt2 = len(b3_t2)
print(f"  Overall: {nc2}/{nt2} = {nc2/nt2*100:.1f}%")
for shock in SHOCKS:
    sub = b3_t2[b3_t2["shock_group"]==shock]
    nc = sub["direction_correct"].sum()
    print(f"  {SHOCK_LABELS[shock]}: {nc}/{len(sub)} = {nc/len(sub)*100:.0f}%")

comp_df.to_csv(f"{OUT}/table_b3a_2d_full_comparison.csv", index=False)
print(f"\nSaved: table_b3a_2d_full_comparison.csv")

# -- 4. Visualization ---------------------------------------------------------
BLUE   = "#4878CF"
GREEN  = "#6ACC65"
CORAL  = "#D65F5F"
ORANGE = "#E67E22"

fig = plt.figure(figsize=(16, 12))
gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.50, wspace=0.38)

# (A) JSD comparison -- h5103
ax = fig.add_subplot(gs[0, 0])
x  = np.arange(len(SHOCKS))
w  = 0.25
for i, (col, lbl, clr) in enumerate([("B1_JSD","B1 (OLogit)",BLUE),
                                       ("B2_JSD","B2 (XGBoost)",GREEN),
                                       ("B3a_JSD","B3a (LLM)",CORAL)]):
    vals = [comp_df[(comp_df["shock"]==s)&(comp_df["target"]=="h5103")][col].values[0]
            for s in SHOCKS]
    ax.bar(x + (i-1)*w, vals, w, color=clr, alpha=0.85, label=lbl)
ax.set_xticks(x)
ax.set_xticklabels(["Disaster","Man-made","Illness","Econ"], fontsize=8)
ax.set_ylabel("JSD (lower = better)")
ax.set_title("JSD: h5103 (Income-Expense Balance)", pad=6)
ax.legend(fontsize=8); ax.spines[["top","right"]].set_visible(False)

# (B) JSD comparison -- h5104
ax = fig.add_subplot(gs[0, 1])
for i, (col, lbl, clr) in enumerate([("B1_JSD","B1",BLUE),("B2_JSD","B2",GREEN),("B3a_JSD","B3a",CORAL)]):
    vals = [comp_df[(comp_df["shock"]==s)&(comp_df["target"]=="h5104")][col].values[0]
            for s in SHOCKS]
    ax.bar(x + (i-1)*w, vals, w, color=clr, alpha=0.85, label=lbl)
ax.set_xticks(x); ax.set_xticklabels(["Disaster","Man-made","Illness","Econ"], fontsize=8)
ax.set_ylabel("JSD (lower = better)")
ax.set_title("JSD: h5104 (Perceived Income Change)", pad=6)
ax.legend(fontsize=8); ax.spines[["top","right"]].set_visible(False)

# (C) JSD comparison -- h5105
ax = fig.add_subplot(gs[0, 2])
for i, (col, lbl, clr) in enumerate([("B1_JSD","B1",BLUE),("B2_JSD","B2",GREEN),("B3a_JSD","B3a",CORAL)]):
    vals = [comp_df[(comp_df["shock"]==s)&(comp_df["target"]=="h5105")][col].values[0]
            for s in SHOCKS]
    ax.bar(x + (i-1)*w, vals, w, color=clr, alpha=0.85, label=lbl)
ax.set_xticks(x); ax.set_xticklabels(["Disaster","Man-made","Illness","Econ"], fontsize=8)
ax.set_ylabel("JSD (lower = better)")
ax.set_title("JSD: h5105 (Perceived Consumption Change)", pad=6)
ax.legend(fontsize=8); ax.spines[["top","right"]].set_visible(False)

# (D) Accuracy comparison (mean of 3 targets, by shock group)
ax = fig.add_subplot(gs[1, 0])
for i, (col, lbl, clr) in enumerate([("B1_Acc","B1",BLUE),("B2_Acc","B2",GREEN),("B3a_Acc","B3a",CORAL)]):
    vals = [comp_df[comp_df["shock"]==s][col].mean() for s in SHOCKS]
    ax.bar(x + (i-1)*w, vals, w, color=clr, alpha=0.85, label=lbl)
ax.axhline(1/5, color="gray", ls="--", lw=1, alpha=0.7, label="Random (20%)")
ax.set_xticks(x); ax.set_xticklabels(["Disaster","Man-made","Illness","Econ"], fontsize=8)
ax.set_ylabel("Accuracy (mean of 3 targets)")
ax.set_title("Prediction Accuracy by Shock Group", pad=6)
ax.legend(fontsize=8); ax.spines[["top","right"]].set_visible(False)

# (E) B3a direction test accuracy (Task1 + Task2)
ax = fig.add_subplot(gs[1, 1])
# Task1 direction accuracy (each shock x 3 targets)
t1_rates = []
for shock in SHOCKS:
    sub = b3_dir[b3_dir["shock_group"]==shock]
    t1_rates.append(sub["direction_correct"].mean() * 100 if len(sub) else np.nan)
# Task2 direction accuracy (each shock x 6 categories)
t2_rates = []
for shock in SHOCKS:
    sub = b3_t2[b3_t2["shock_group"]==shock]
    t2_rates.append(sub["direction_correct"].mean() * 100 if len(sub) else np.nan)
ax.bar(x - 0.2, t1_rates, 0.38, color=CORAL, alpha=0.85, label="Task1 (Perception Delta)")
ax.bar(x + 0.2, t2_rates, 0.38, color=ORANGE, alpha=0.85, label="Task2 (Consumption Delta)")
ax.axhline(50, color="gray", ls="--", lw=1, alpha=0.7, label="Random baseline (50%)")
ax.set_xticks(x); ax.set_xticklabels(["Disaster","Man-made","Illness","Econ"], fontsize=8)
ax.set_ylabel("Direction Accuracy (%)")
ax.set_ylim(0, 120)
ax.set_title("B3a (LLM) Direction Test Accuracy\nby Shock Group", pad=6)
ax.legend(fontsize=8); ax.spines[["top","right"]].set_visible(False)
for xi, (v1, v2) in enumerate(zip(t1_rates, t2_rates)):
    if not np.isnan(v1): ax.text(xi-0.2, v1+2, f"{v1:.0f}%", ha="center", fontsize=7.5)
    if not np.isnan(v2): ax.text(xi+0.2, v2+2, f"{v2:.0f}%", ha="center", fontsize=7.5)

# (F) Summary table
ax = fig.add_subplot(gs[1, 2])
ax.axis("off")

summary_data = [
    ["Metric",              "B1\n(OLogit)", "B2\n(XGBoost)", "B3a\n(LLM)"],
    ["Avg JSD (h5103)",     f"{comp_df[comp_df['target']=='h5103']['B1_JSD'].mean():.3f}",
                            f"{comp_df[comp_df['target']=='h5103']['B2_JSD'].mean():.3f}",
                            f"{comp_df[comp_df['target']=='h5103']['B3a_JSD'].mean():.3f}"],
    ["Avg JSD (h5104)",     f"{comp_df[comp_df['target']=='h5104']['B1_JSD'].mean():.3f}",
                            f"{comp_df[comp_df['target']=='h5104']['B2_JSD'].mean():.3f}",
                            f"{comp_df[comp_df['target']=='h5104']['B3a_JSD'].mean():.3f}"],
    ["Avg JSD (h5105)",     f"{comp_df[comp_df['target']=='h5105']['B1_JSD'].mean():.3f}",
                            f"{comp_df[comp_df['target']=='h5105']['B2_JSD'].mean():.3f}",
                            f"{comp_df[comp_df['target']=='h5105']['B3a_JSD'].mean():.3f}"],
    ["Avg Accuracy",        f"{comp_df['B1_Acc'].mean():.3f}",
                            f"{comp_df['B2_Acc'].mean():.3f}",
                            f"{comp_df['B3a_Acc'].mean():.3f}"],
    ["Direction (Task1)",   "N/A", "N/A", f"{n_correct/n_total*100:.0f}%"],
    ["Direction (Task2)",   "N/A", "N/A", f"{nc2/nt2*100:.0f}%"],
]

tbl = ax.table(cellText=summary_data[1:], colLabels=summary_data[0],
               loc="center", cellLoc="center")
tbl.auto_set_font_size(False)
tbl.set_fontsize(8.5)
tbl.scale(1, 1.6)
for (r, c), cell in tbl.get_celld().items():
    if r == 0:
        cell.set_facecolor("#2C3E50"); cell.set_text_props(color="white", fontweight="bold")
    elif c == 0:
        cell.set_facecolor("#ECF0F1")
    elif c == 3:
        cell.set_facecolor("#FDECEA")
    cell.set_edgecolor("white")
ax.set_title("Summary: All Baselines vs B3a (LLM)", pad=10, fontsize=9)

fig.suptitle("2D B3a: B1 (Ordered Logit) vs B2 (XGBoost) vs B3a (LLM Uncalibrated)\n"
             "Distribution Fit | Accuracy | Causal Direction Test",
             fontsize=11, y=1.01)
plt.savefig(f"{OUT}/fig_b3a_2d_full_comparison.png", dpi=150, bbox_inches="tight")
plt.close()
print(f"Saved: outputs/2D/LLM/fig_b3a_2d_full_comparison.png")
print("Done.")
