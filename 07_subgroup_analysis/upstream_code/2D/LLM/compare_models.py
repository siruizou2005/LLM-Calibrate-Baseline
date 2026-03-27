"""
Multi-model results aggregator for 2D LLM pipeline.

Reads outputs from outputs/2D/LLM/model_comparison/{model_name}/
and produces:
  outputs/2D/LLM/model_comparison/summary_direction.csv
  outputs/2D/LLM/model_comparison/summary_jsd.csv
  outputs/2D/LLM/model_comparison/summary_t2_direction.csv
  outputs/2D/LLM/model_comparison/fig_model_comparison.png

Usage:
  python3 code/2D/LLM/compare_models.py
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import warnings
warnings.filterwarnings("ignore")

BASE      = "/Users/zousirui/Desktop/LLM-Calibrate"
COMP_ROOT = f"{BASE}/outputs/2D/LLM/model_comparison"

MODELS = [
    "gemini-3-flash-preview",
    "gemini-2.5-flash",
    "gemini-2.5-pro",
    "claude-sonnet-4-6",
    "claude-haiku-4-5-20251001",
    "gpt-4.1",
    "gpt-4o-mini",
    "deepseek-chat",
]

MODEL_SHORT = {
    "gemini-3-flash-preview":    "Gemini-3-flash",
    "gemini-2.5-flash":          "Gemini-2.5-flash",
    "gemini-2.5-pro":            "Gemini-2.5-pro",
    "claude-sonnet-4-6":         "Claude-Sonnet",
    "claude-haiku-4-5-20251001": "Claude-Haiku",
    "gpt-4.1":                   "GPT-4.1",
    "gpt-4o-mini":               "GPT-4o-mini",
    "deepseek-chat":             "DeepSeek-chat",
}

PROVIDER_COLOR = {
    "gemini-3-flash-preview":    "#4285F4",
    "gemini-2.5-flash":          "#34A853",
    "gemini-2.5-pro":            "#0F9D58",
    "claude-sonnet-4-6":         "#D65F5F",
    "claude-haiku-4-5-20251001": "#E67E22",
    "gpt-4.1":                   "#412991",
    "gpt-4o-mini":               "#7B68EE",
    "deepseek-chat":             "#2C3E50",
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 8,
})


def load_model(model_name):
    safe = model_name.replace("/", "_").replace(":", "_")
    d    = f"{COMP_ROOT}/{safe}"
    out  = {"model": model_name, "short": MODEL_SHORT.get(model_name, model_name)}
    try:
        out["dir_t1"]  = pd.read_csv(f"{d}/table_b3a_2d_direction.csv")
        out["jsd_t1"]  = pd.read_csv(f"{d}/table_b3a_2d_t1_jsd.csv")
        out["dir_t2"]  = pd.read_csv(f"{d}/table_b3a_2d_t2_direction.csv")
        out["t2_con"]  = pd.read_csv(f"{d}/b3a_2d_t2_consumption.csv")
        out["status"]  = "ok"
    except FileNotFoundError as e:
        out["status"] = f"missing: {e.filename.split('/')[-1]}"
    return out


# ── Load all models ───────────────────────────────────────────────────────────
print("Loading model results...")
model_data = [load_model(m) for m in MODELS]
ok_models  = [d for d in model_data if d["status"] == "ok"]
print(f"  Loaded: {len(ok_models)}/{len(MODELS)} models")
for d in model_data:
    icon = "✓" if d["status"] == "ok" else "✗"
    print(f"  {icon} {d['model']:<35} {d['status']}")


# ── Build summary tables ──────────────────────────────────────────────────────

# 1. Task1 Direction Test (per variable + overall)
dir_rows = []
for d in ok_models:
    df   = d["dir_t1"]
    row  = {"model": d["model"], "short": d["short"]}
    row["t1_direction_overall"] = round(df["direction_correct"].mean() * 100, 1)
    for var in ["h5103", "h5104", "h5105"]:
        sub = df[df["variable"] == var]
        row[f"t1_dir_{var}"] = round(sub["direction_correct"].mean() * 100, 1)
    dir_rows.append(row)

df_dir = pd.DataFrame(dir_rows)
df_dir.to_csv(f"{COMP_ROOT}/summary_direction_t1.csv", index=False)
print(f"\nSaved: summary_direction_t1.csv")

# 2. Task1 JSD (per variable, mean across shock groups excl. control)
jsd_rows = []
for d in ok_models:
    df  = d["jsd_t1"]
    row = {"model": d["model"], "short": d["short"]}
    shock_only = df[df["shock_group"] != "control"]
    row["t1_jsd_mean"] = round(shock_only["B3a_JSD"].mean(), 4)
    for var in ["h5103", "h5104", "h5105"]:
        sub = shock_only[shock_only["variable"] == var]
        row[f"t1_jsd_{var}"] = round(sub["B3a_JSD"].mean(), 4)
    row["t1_acc_mean"] = round(shock_only["B3a_Acc"].mean(), 4)
    jsd_rows.append(row)

df_jsd = pd.DataFrame(jsd_rows)
df_jsd.to_csv(f"{COMP_ROOT}/summary_jsd_t1.csv", index=False)
print(f"Saved: summary_jsd_t1.csv")

# 3. Task2 Direction Test (per shock group + overall)
t2_rows = []
for d in ok_models:
    df  = d["dir_t2"]
    row = {"model": d["model"], "short": d["short"]}
    row["t2_direction_overall"] = round(df["direction_correct"].mean() * 100, 1)
    for grp in ["disaster", "manmade", "illness", "econ"]:
        sub = df[df["shock_group"] == grp]
        row[f"t2_dir_{grp}"] = round(sub["direction_correct"].mean() * 100, 1) if len(sub) else np.nan
    # illness medical delta (key signal)
    t2c = d["t2_con"]
    ctrl_med = t2c[t2c["shock_group"] == "control"]["medical_pred"].mean()
    ill_med  = t2c[t2c["shock_group"] == "illness"]["medical_pred"].mean()
    row["t2_illness_medical_delta_llm"] = round(ill_med - ctrl_med, 2)
    # true delta (same for all models, derived from same sample)
    ctrl_true = t2c[t2c["shock_group"] == "control"]["medical_true_pct"].mean()
    ill_true  = t2c[t2c["shock_group"] == "illness"]["medical_true_pct"].mean()
    row["t2_illness_medical_delta_true"] = round(ill_true - ctrl_true, 2)
    t2_rows.append(row)

df_t2 = pd.DataFrame(t2_rows)
df_t2.to_csv(f"{COMP_ROOT}/summary_direction_t2.csv", index=False)
print(f"Saved: summary_direction_t2.csv")

# ── Print summary ─────────────────────────────────────────────────────────────
print(f"\n{'='*75}")
print(f"{'Model':<25} {'T1-Dir%':>7} {'T1-JSD':>7} {'T1-Acc':>7} {'T2-Dir%':>8} {'Ill-MedΔ':>9}")
print(f"{'':25} {'(overall)':>7} {'(mean)':>7} {'(mean)':>7} {'(overall)':>8} {'LLM/True':>9}")
print("-"*75)
for i, row in df_dir.iterrows():
    jrow = df_jsd[df_jsd["model"] == row["model"]].iloc[0]
    t2row = df_t2[df_t2["model"] == row["model"]].iloc[0]
    print(
        f"  {row['short']:<23} {row['t1_direction_overall']:>7.1f}% "
        f"{jrow['t1_jsd_mean']:>7.4f} {jrow['t1_acc_mean']:>7.4f} "
        f"{t2row['t2_direction_overall']:>8.1f}% "
        f"{t2row['t2_illness_medical_delta_llm']:>5.1f}/{t2row['t2_illness_medical_delta_true']:>4.1f}"
    )

# ── Visualization ─────────────────────────────────────────────────────────────
if len(ok_models) == 0:
    print("\nNo models loaded, skipping figure.")
    exit()

shorts  = [d["short"] for d in ok_models if d["model"] in df_dir["model"].values]
colors  = [PROVIDER_COLOR[d["model"]] for d in ok_models if d["model"] in df_dir["model"].values]
x       = np.arange(len(shorts))

fig = plt.figure(figsize=(18, 12))
gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.55, wspace=0.40)

# (A) Task1 Direction accuracy overall
ax = fig.add_subplot(gs[0, 0])
vals = df_dir["t1_direction_overall"].values
bars = ax.bar(x, vals, color=colors, alpha=0.85, edgecolor="white", linewidth=0.5)
for bar, v in zip(bars, vals):
    ax.text(bar.get_x() + bar.get_width()/2, v + 0.5, f"{v:.0f}%",
            ha="center", va="bottom", fontsize=7.5)
ax.axhline(50, color="gray", ls="--", lw=1, alpha=0.6, label="Random (50%)")
ax.set_xticks(x); ax.set_xticklabels(shorts, rotation=30, ha="right")
ax.set_ylabel("Direction Accuracy (%)"); ax.set_ylim(0, 115)
ax.set_title("Task1: Direction Test\n(% correct sign, 12 comparisons)", pad=6)
ax.legend(fontsize=7); ax.spines[["top", "right"]].set_visible(False)

# (B) Task1 JSD mean (lower = better)
ax = fig.add_subplot(gs[0, 1])
vals = df_jsd["t1_jsd_mean"].values
bars = ax.bar(x, vals, color=colors, alpha=0.85, edgecolor="white", linewidth=0.5)
for bar, v in zip(bars, vals):
    ax.text(bar.get_x() + bar.get_width()/2, v + 0.005, f"{v:.3f}",
            ha="center", va="bottom", fontsize=7.5)
ax.set_xticks(x); ax.set_xticklabels(shorts, rotation=30, ha="right")
ax.set_ylabel("Mean JSD (lower = better)")
ax.set_title("Task1: Distribution Fit (JSD)\n(mean across shock groups × 3 variables)", pad=6)
ax.spines[["top", "right"]].set_visible(False)

# (C) Task1 Accuracy mean
ax = fig.add_subplot(gs[0, 2])
vals = df_jsd["t1_acc_mean"].values
bars = ax.bar(x, vals, color=colors, alpha=0.85, edgecolor="white", linewidth=0.5)
for bar, v in zip(bars, vals):
    ax.text(bar.get_x() + bar.get_width()/2, v + 0.003, f"{v:.3f}",
            ha="center", va="bottom", fontsize=7.5)
ax.axhline(0.2, color="gray", ls="--", lw=1, alpha=0.6, label="Random (20%)")
ax.set_xticks(x); ax.set_xticklabels(shorts, rotation=30, ha="right")
ax.set_ylabel("Accuracy (mean)"); ax.set_ylim(0, 0.65)
ax.set_title("Task1: Classification Accuracy\n(mean across shock groups × 3 variables)", pad=6)
ax.legend(fontsize=7); ax.spines[["top", "right"]].set_visible(False)

# (D) Task2 Direction accuracy overall
ax = fig.add_subplot(gs[1, 0])
vals = df_t2["t2_direction_overall"].values
bars = ax.bar(x, vals, color=colors, alpha=0.85, edgecolor="white", linewidth=0.5)
for bar, v in zip(bars, vals):
    ax.text(bar.get_x() + bar.get_width()/2, v + 0.5, f"{v:.0f}%",
            ha="center", va="bottom", fontsize=7.5)
ax.axhline(50, color="gray", ls="--", lw=1, alpha=0.6, label="Random (50%)")
ax.set_xticks(x); ax.set_xticklabels(shorts, rotation=30, ha="right")
ax.set_ylabel("Direction Accuracy (%)"); ax.set_ylim(0, 115)
ax.set_title("Task2: Consumption Structure\nDirection Test (24 comparisons)", pad=6)
ax.legend(fontsize=7); ax.spines[["top", "right"]].set_visible(False)

# (E) Illness medical delta (LLM vs true)
ax = fig.add_subplot(gs[1, 1])
true_delta = df_t2["t2_illness_medical_delta_true"].values[0]
llm_deltas = df_t2["t2_illness_medical_delta_llm"].values
bars = ax.bar(x, llm_deltas, color=colors, alpha=0.85, edgecolor="white", linewidth=0.5)
ax.axhline(true_delta, color="#E74C3C", ls="--", lw=2, label=f"True: +{true_delta:.1f}ppt")
for bar, v in zip(bars, llm_deltas):
    ax.text(bar.get_x() + bar.get_width()/2, v + 0.2, f"{v:+.1f}",
            ha="center", va="bottom", fontsize=7.5)
ax.set_xticks(x); ax.set_xticklabels(shorts, rotation=30, ha="right")
ax.set_ylabel("Medical share delta vs control (ppt)")
ax.set_title("Task2: Illness Medical Expenditure Δ\n(LLM prediction vs true +19.3ppt)", pad=6)
ax.legend(fontsize=8); ax.spines[["top", "right"]].set_visible(False)

# (F) JSD per variable breakdown
ax = fig.add_subplot(gs[1, 2])
w  = 0.25
for ci, (var, clr, lbl) in enumerate(zip(
        ["h5103", "h5104", "h5105"],
        ["#4878CF", "#6ACC65", "#D65F5F"],
        ["h5103", "h5104", "h5105"])):
    vals = df_jsd[f"t1_jsd_{var}"].values
    ax.bar(x + (ci-1)*w, vals, w, color=clr, alpha=0.85, label=lbl)
ax.set_xticks(x); ax.set_xticklabels(shorts, rotation=30, ha="right")
ax.set_ylabel("Mean JSD (lower = better)")
ax.set_title("Task1: JSD by Variable\n(mean across shock groups)", pad=6)
ax.legend(fontsize=8); ax.spines[["top", "right"]].set_visible(False)

fig.suptitle(
    "2D LLM Multi-Model Comparison  |  Task1: Perception  |  Task2: Consumption Structure",
    fontsize=12, y=1.01
)
plt.savefig(f"{COMP_ROOT}/fig_model_comparison.png", dpi=150, bbox_inches="tight")
plt.close()
print(f"\nSaved: fig_model_comparison.png")
print("Done.")
