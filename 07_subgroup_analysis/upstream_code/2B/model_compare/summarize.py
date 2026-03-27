"""
Cross-model comparison summary for 2B LLM pipeline.
Reads outputs from outputs/2B/model_compare/{model_slug}/
Produces:
  outputs/2B/model_compare/summary_table.csv   -- full metrics table
  outputs/2B/model_compare/fig_model_compare.png
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Patch
import os

BASE = "/Users/zousirui/Desktop/Berkeley/暑研/LLM-Calibrate"
MC   = f"{BASE}/outputs/2B/model_compare"

GROUPS = [
    ("gemini-3-flash-preview_en",    "Gemini-3-Flash\n(EN)"),
    ("gemini-2.5-flash_en",          "Gemini-2.5-Flash\n(EN)"),
    ("gemini-2.5-pro_en",            "Gemini-2.5-Pro\n(EN)"),
    ("claude-sonnet-4-6_en",         "Claude-Sonnet-4.6\n(EN)"),
    ("claude-haiku-4-5-20251001_en", "Claude-Haiku-4.5\n(EN)"),
    ("gpt-4.1_en",                   "GPT-4.1\n(EN)"),
    ("gpt-4o-mini_en",               "GPT-4o-Mini\n(EN)"),
    ("deepseek-chat_en",             "DeepSeek\n(EN)"),
    ("deepseek-chat_cn",             "DeepSeek\n(CN)"),
]

rows = []
for slug, label in GROUPS:
    d = f"{MC}/{slug}"
    row = {"model": slug, "label": label}

    # T1 evaluation
    t1f = f"{d}/table_t1_eval.csv"
    if os.path.exists(t1f):
        t1 = pd.read_csv(t1f)
        for var in ["h5103", "h5104", "h5105"]:
            r = t1[t1["variable"] == var]
            if len(r):
                r = r.iloc[0]
                row[f"T1_{var}_JSD"] = r["JSD"]
                row[f"T1_{var}_Acc"] = r["Accuracy"]
        # avg JSD across 3 variables
        jsds = [row.get(f"T1_{v}_JSD") for v in ["h5103","h5104","h5105"]]
        row["T1_avg_JSD"] = np.mean([j for j in jsds if j is not None])
    else:
        row["T1_avg_JSD"] = np.nan

    # T2 evaluation (consumption structure)
    t2f = f"{d}/table_t2_eval.csv"
    if os.path.exists(t2f):
        t2 = pd.read_csv(t2f)
        row["T2_avg_JSD"] = t2["JSD"].mean()
        row["T2_avg_MAE"] = t2["MAE_ppt"].mean()
    else:
        row["T2_avg_JSD"] = np.nan
        row["T2_avg_MAE"] = np.nan

    # T3 evaluation (mechanism: h5105 with income known)
    t3f = f"{d}/table_t3_eval.csv"
    if os.path.exists(t3f):
        t3 = pd.read_csv(t3f)
        r_t3 = t3[t3["tag"] == "Task3 (income known)"]
        r_delta = t3[t3["tag"].str.startswith("Delta")]
        if len(r_t3):
            row["T3_JSD"]      = r_t3.iloc[0]["JSD"]
            row["T3_Acc"]      = r_t3.iloc[0]["Accuracy"]
            row["T3_Spearman"] = r_t3.iloc[0]["Spearman"]
        if len(r_delta):
            row["T3_dJSD"]      = r_delta.iloc[0]["JSD"]
            row["T3_dAcc"]      = r_delta.iloc[0]["Accuracy"]
            row["T3_dSpearman"] = r_delta.iloc[0]["Spearman"]
    else:
        for k in ["T3_JSD","T3_Acc","T3_Spearman","T3_dJSD","T3_dAcc","T3_dSpearman"]:
            row[k] = np.nan

    rows.append(row)

df = pd.DataFrame(rows)

# Save summary table
out_cols = [
    "model",
    "T1_h5103_JSD","T1_h5103_Acc",
    "T1_h5104_JSD","T1_h5104_Acc",
    "T1_h5105_JSD","T1_h5105_Acc",
    "T1_avg_JSD",
    "T2_avg_JSD","T2_avg_MAE",
    "T3_JSD","T3_Acc","T3_Spearman",
    "T3_dJSD","T3_dAcc","T3_dSpearman",
]
df[out_cols].to_csv(f"{MC}/summary_table.csv", index=False)
print("Saved summary_table.csv\n")

# --- Print text table ---
print("=" * 100)
print(f"{'Model':<32} {'h5103-JSD':>9} {'h5104-JSD':>9} {'h5105-JSD':>9} {'T1-avg':>7} "
      f"{'T2-avgJSD':>10} {'T3-JSD':>7} {'T3-dAcc':>8} {'T3-dSpear':>10}")
print("-" * 100)
for _, r in df.iterrows():
    def fmt(v, dec=3): return f"{v:.{dec}f}" if pd.notna(v) else "  n/a "
    print(f"{r['model']:<32} {fmt(r['T1_h5103_JSD']):>9} {fmt(r['T1_h5104_JSD']):>9} "
          f"{fmt(r['T1_h5105_JSD']):>9} {fmt(r['T1_avg_JSD']):>7} "
          f"{fmt(r['T2_avg_JSD']):>10} {fmt(r['T3_JSD']):>7} "
          f"{fmt(r.get('T3_dAcc'), 3):>8} {fmt(r.get('T3_dSpearman'), 3):>10}")
print("=" * 100)
print("Note: Lower JSD = better. dAcc/dSpearman = Task3 - Task1 improvement (higher = better).")
print("      gemini-2.5-pro and claude-haiku: T2/T3 not available (credit/time issue).")

# --- Visualization ---
labels = [r["label"] for _, r in df.iterrows()]
n = len(df)
x = np.arange(n)

COLORS = {
    "gemini-3-flash-preview_en":    "#4878CF",
    "gemini-2.5-flash_en":          "#6ACC65",
    "gemini-2.5-pro_en":            "#56A0D3",
    "claude-sonnet-4-6_en":         "#E8845A",
    "claude-haiku-4-5-20251001_en": "#F0B430",
    "gpt-4.1_en":                   "#8B5CF6",
    "gpt-4o-mini_en":               "#A855F7",
    "deepseek-chat_en":             "#D65F5F",
    "deepseek-chat_cn":             "#B5413F",
}
bar_colors = [COLORS.get(r["model"], "#888") for _, r in df.iterrows()]

fig = plt.figure(figsize=(18, 13))
gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.55, wspace=0.38)

# --- Panel A: T1 JSD per variable ---
ax_a = fig.add_subplot(gs[0, :2])
w = 0.24
for vi, var in enumerate(["h5103", "h5104", "h5105"]):
    vals = df[f"T1_{var}_JSD"].values
    offset = (vi - 1) * w
    bars = ax_a.bar(x + offset, vals, w, color=bar_colors, alpha=0.85, edgecolor="white",
                    label=None)
    # hatch by variable
    hatches = ["", "//", "xx"]
    for bar in bars:
        bar.set_hatch(hatches[vi])

# Dummy patches for variable legend
from matplotlib.patches import Patch as P
var_patches = [P(fc="grey", hatch="",   label="h5103 (Income-Exp Balance)"),
               P(fc="grey", hatch="//", label="h5104 (Income Change)"),
               P(fc="grey", hatch="xx", label="h5105 (Consumption Change)")]
ax_a.legend(handles=var_patches, fontsize=8, loc="upper right")
ax_a.set_xticks(x); ax_a.set_xticklabels(labels, fontsize=7.5)
ax_a.set_ylabel("JSD (lower = better)")
ax_a.set_title("Task1: Perception Variable JSD by Model", fontsize=10, pad=6)
ax_a.spines[["top","right"]].set_visible(False)
# Mark missing (nan) with grey annotation
for i, r in df.iterrows():
    if pd.isna(r["T1_h5103_JSD"]):
        ax_a.text(i, 0.02, "n/a", ha="center", va="bottom", fontsize=7, color="grey")

# --- Panel B: T1 avg JSD ranking ---
ax_b = fig.add_subplot(gs[0, 2])
sorted_df = df.dropna(subset=["T1_avg_JSD"]).sort_values("T1_avg_JSD")
bc = [COLORS.get(r["model"], "#888") for _, r in sorted_df.iterrows()]
bars = ax_b.barh(sorted_df["label"], sorted_df["T1_avg_JSD"], color=bc, alpha=0.85, edgecolor="white")
for bar, v in zip(bars, sorted_df["T1_avg_JSD"]):
    ax_b.text(v + 0.003, bar.get_y() + bar.get_height()/2,
              f"{v:.3f}", va="center", fontsize=8, fontweight="bold")
ax_b.set_xlabel("Avg JSD (lower = better)")
ax_b.set_title("Task1: Avg JSD Ranking", fontsize=10, pad=6)
ax_b.spines[["top","right"]].set_visible(False)

# --- Panel C: T2 avg JSD ---
ax_c = fig.add_subplot(gs[1, 0])
df_t2 = df.dropna(subset=["T2_avg_JSD"])
bc2 = [COLORS.get(r["model"], "#888") for _, r in df_t2.iterrows()]
bars = ax_c.bar(range(len(df_t2)), df_t2["T2_avg_JSD"].values, color=bc2, alpha=0.85, edgecolor="white")
for bar, v in zip(bars, df_t2["T2_avg_JSD"]):
    ax_c.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
              f"{v:.3f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
ax_c.set_xticks(range(len(df_t2)))
ax_c.set_xticklabels(df_t2["label"].values, fontsize=7)
ax_c.set_ylabel("Avg JSD across 6 categories")
ax_c.set_title("Task2: Consumption Structure\n(avg JSD, lower = better)", fontsize=9, pad=6)
ax_c.spines[["top","right"]].set_visible(False)
ax_c.text(0.02, 0.95, "gemini-2.5-pro &\nclaude-haiku: n/a",
          transform=ax_c.transAxes, fontsize=7, color="grey", va="top")

# --- Panel D: T3 JSD vs T1 h5105 JSD (improvement) ---
ax_d = fig.add_subplot(gs[1, 1])
df_t3 = df.dropna(subset=["T3_JSD","T1_h5105_JSD"])
bc3 = [COLORS.get(r["model"], "#888") for _, r in df_t3.iterrows()]
w2 = 0.35
xi = np.arange(len(df_t3))
b1 = ax_d.bar(xi - w2/2, df_t3["T1_h5105_JSD"].values, w2,
               color=bc3, alpha=0.6, edgecolor="white", label="T1 (no income)")
b2 = ax_d.bar(xi + w2/2, df_t3["T3_JSD"].values, w2,
               color=bc3, alpha=0.9, edgecolor="white", hatch="//", label="T3 (+income known)")
for bar, v in zip(b2, df_t3["T3_JSD"].values):
    ax_d.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
              f"{v:.3f}", ha="center", va="bottom", fontsize=7.5)
ax_d.set_xticks(xi)
ax_d.set_xticklabels(df_t3["label"].values, fontsize=7)
ax_d.set_ylabel("JSD (h5105)")
ax_d.set_title("Task3 Mechanism: h5105 JSD\nT1 (no income) vs T3 (+income)", fontsize=9, pad=6)
ax_d.legend(fontsize=8)
ax_d.spines[["top","right"]].set_visible(False)

# --- Panel E: T3 Spearman improvement ---
ax_e = fig.add_subplot(gs[1, 2])
df_t3b = df.dropna(subset=["T3_dSpearman"])
bc4 = [COLORS.get(r["model"], "#888") for _, r in df_t3b.iterrows()]
colors_sign = ["#D65F5F" if v < 0 else "#4878CF" for v in df_t3b["T3_dSpearman"]]
bars = ax_e.bar(range(len(df_t3b)), df_t3b["T3_dSpearman"].values,
                color=colors_sign, alpha=0.85, edgecolor="white")
ax_e.axhline(0, color="black", lw=0.8, ls="--")
for bar, v in zip(bars, df_t3b["T3_dSpearman"].values):
    va = "bottom" if v >= 0 else "top"
    offset = 0.004 if v >= 0 else -0.004
    ax_e.text(bar.get_x() + bar.get_width()/2, v + offset,
              f"{v:+.3f}", ha="center", va=va, fontsize=8, fontweight="bold")
ax_e.set_xticks(range(len(df_t3b)))
ax_e.set_xticklabels(df_t3b["label"].values, fontsize=7)
ax_e.set_ylabel("ΔSpearman (T3 − T1)")
ax_e.set_title("Task3: Mechanism Strength\n(ΔSpearman, higher = income matters more)", fontsize=9, pad=6)
ax_e.spines[["top","right"]].set_visible(False)

fig.suptitle(
    "9-Model Comparison: Full 2B Pipeline  |  N=200 Sample (CHFS 2017→2019)\n"
    "Task1: Perception (h5103/h5104/h5105)  |  Task2: Consumption Structure  |  Task3: Income Mechanism",
    fontsize=11, y=1.01
)

# Color legend
legend_patches = [Patch(fc=COLORS[slug], label=label.replace("\n"," "))
                  for slug, label in GROUPS if slug in COLORS]
fig.legend(handles=legend_patches, loc="lower center", ncol=5,
           bbox_to_anchor=(0.5, -0.06), fontsize=7.5, framealpha=0.9)

plt.savefig(f"{MC}/fig_model_compare.png", dpi=150, bbox_inches="tight")
plt.close()
print(f"\nSaved: outputs/2B/model_compare/fig_model_compare.png")
print(f"Saved: outputs/2B/model_compare/summary_table.csv")
