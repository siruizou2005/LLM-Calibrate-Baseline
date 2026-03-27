"""
B3a Step 1 (N=500): Random sampling of 500 households + distribution validation

Outputs:
  outputs/2B/LLM_500/b3a_sample_500.csv        -- 500-household sample
  outputs/2B/LLM_500/table_b3a_sampling.csv    -- distribution comparison (chi2/KS p-values)
  outputs/2B/LLM_500/fig_b3a_sampling.png      -- distribution comparison figure
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.stats import chi2_contingency, ks_2samp, chisquare
import os
import warnings
warnings.filterwarnings("ignore")

# -- Path configuration -------------------------------------------------------
BASE = "/Users/zousirui/Desktop/Berkeley/暑研/LLM-Calibrate"
OUT  = f"{BASE}/outputs/2B/LLM_500"
os.makedirs(OUT, exist_ok=True)

RANDOM_STATE = 0
N_SAMPLE     = 500

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
})

# -- 1. Load data -------------------------------------------------------------
print("Loading data...")
df = pd.read_csv(f"{BASE}/Data-panel/master_panel.csv")
print(f"  Full dataset: {len(df):,} rows x {df.shape[1]} cols")

# -- 2. Filter: drop rows with missing required variables ---------------------
required_cols = ["h5103", "h5104", "h5105", "total_consump_19",
                 "age_19", "sex_19", "edu_19", "rural", "prov",
                 "region", "city_level", "total_income_19",
                 "total_asset_19", "h3104", "h3101"]

before = len(df)
df_valid = df.dropna(subset=required_cols).copy()
print(f"  After dropping rows with missing required cols: {len(df_valid):,} "
      f"(dropped {before - len(df_valid):,})")

# Treat missing total_debt_19 as 0 (no debt)
df_valid["total_debt_19"] = df_valid["total_debt_19"].fillna(0)

# -- 3. Random sample of 500 households ----------------------------------------
sample = df_valid.sample(n=N_SAMPLE, random_state=RANDOM_STATE).reset_index(drop=True)
sample.to_csv(f"{OUT}/b3a_sample_500.csv", index=False)
print(f"\nSampled {N_SAMPLE} households -> saved to {OUT}/b3a_sample_500.csv")

# -- 4. Distribution validation helpers ---------------------------------------

def chi2_pct_table(full, samp, col, labels=None):
    """Return (comparison DataFrame, chi2 p-value)."""
    cats = sorted(full[col].dropna().unique())
    full_pct = full[col].value_counts(normalize=True).reindex(cats, fill_value=0)
    samp_pct = samp[col].value_counts(normalize=True).reindex(cats, fill_value=0)
    samp_cnt = samp[col].value_counts().reindex(cats, fill_value=0)
    _, p = chisquare(samp_cnt.values, f_exp=full_pct.values * len(samp))
    tbl = pd.DataFrame({
        "category":   [labels[c] if labels else str(c) for c in cats],
        "full_pct":   (full_pct.values * 100).round(1),
        "sample_pct": (samp_pct.values * 100).round(1),
        "diff_ppt":   ((samp_pct.values - full_pct.values) * 100).round(1),
    })
    return tbl, round(p, 4)


def ks_quantile_table(full, samp, col):
    """Return (quantile comparison DataFrame, KS p-value)."""
    f_vals = full[col].dropna().values
    s_vals = samp[col].dropna().values
    _, p = ks_2samp(f_vals, s_vals)
    quantiles = [0.1, 0.25, 0.5, 0.75, 0.9]
    tbl = pd.DataFrame({
        "quantile": [f"P{int(q*100)}" for q in quantiles],
        "full":     np.quantile(f_vals, quantiles).round(0).astype(int),
        "sample":   np.quantile(s_vals, quantiles).round(0).astype(int),
    })
    return tbl, round(p, 4)

# -- 5. Run checks across dimensions ------------------------------------------
RURAL_LBL  = {0: "Urban", 1: "Rural"}
REGION_LBL = {1: "Eastern", 2: "Central", 3: "Western", 4: "Northeast"}
CITY_LBL   = {1: "Tier-1", 2: "Tier-2", 3: "Tier-3+"}
EDU_LBL    = {1: "No formal edu", 2: "Primary", 3: "Middle school",
              4: "High school", 5: "Junior college", 6: "Bachelor",
              7: "Master", 8: "PhD", 9: "Other"}
H3104_LBL  = {1: "High risk/return", 2: "Above-avg risk", 3: "Avg risk",
              4: "Below-avg risk",   5: "Low risk/no loss", 6: "No risk"}
H5103_LBL  = {1: "Far above exp.", 2: "Slightly above", 3: "Balanced",
              4: "Slightly below",  5: "Far below exp."}
H5104_LBL  = {1: "Increased a lot", 2: "Increased a little", 3: "Unchanged",
              4: "Decreased a little", 5: "Decreased a lot"}
H5105_LBL  = H5104_LBL.copy()

cat_checks = [
    ("rural",      "Residence type",        RURAL_LBL),
    ("region",     "Region",                REGION_LBL),
    ("city_level", "City tier",             CITY_LBL),
    ("edu_19",     "Education",             EDU_LBL),
    ("h3104",      "Risk preference",       H3104_LBL),
    ("h5103",      "H5103 inc-exp balance", H5103_LBL),
    ("h5104",      "H5104 income change",   H5104_LBL),
    ("h5105",      "H5105 consump. change", H5105_LBL),
]

cont_checks = [
    ("age_19",          "Age"),
    ("total_income_19", "Total income (CNY)"),
]

results_summary = []

print("\n" + "="*60)
print(f"Distribution Validation: N={N_SAMPLE} vs Full Sample (N={len(df_valid):,})")
print("="*60)

cat_tbls = {}
for col, name, lbls in cat_checks:
    tbl, p = chi2_pct_table(df_valid, sample, col, lbls)
    cat_tbls[col] = tbl
    flag = " !" if p < 0.05 else ""
    print(f"\n[{name}]  chi2 p={p}{flag}")
    print(tbl.to_string(index=False))
    results_summary.append({"dimension": name, "variable": col, "test": "chi2",
                             "p_value": p, "warning": "Yes" if p < 0.05 else "No"})

cont_tbls = {}
for col, name in cont_checks:
    tbl, p = ks_quantile_table(df_valid, sample, col)
    cont_tbls[col] = tbl
    flag = " !" if p < 0.05 else ""
    print(f"\n[{name}]  KS p={p}{flag}")
    print(tbl.to_string(index=False))
    results_summary.append({"dimension": name, "variable": col, "test": "KS",
                             "p_value": p, "warning": "Yes" if p < 0.05 else "no"})

summary_df = pd.DataFrame(results_summary)
summary_df.to_csv(f"{OUT}/table_b3a_sampling.csv", index=False)
print(f"\nSaved: {OUT}/table_b3a_sampling.csv")

# -- 6. Visualization ---------------------------------------------------------
BLUE  = "#4878CF"
CORAL = "#D65F5F"

fig = plt.figure(figsize=(16, 18))
gs  = gridspec.GridSpec(4, 3, figure=fig, hspace=0.55, wspace=0.35)


def plot_cat(ax, tbl, title, p):
    x = np.arange(len(tbl))
    w = 0.35
    ax.bar(x - w/2, tbl["full_pct"],   w, label=f"Full (N={len(df_valid):,})", color=BLUE,  alpha=0.85)
    ax.bar(x + w/2, tbl["sample_pct"], w, label=f"Sample N={N_SAMPLE}",        color=CORAL, alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(tbl["category"], rotation=30, ha="right")
    ax.set_ylabel("Share (%)")
    flag = " !" if p < 0.05 else ""
    ax.set_title(f"{title}  (p={p}){flag}", pad=6)
    ax.legend(loc="upper right", framealpha=0.6)
    ax.spines[["top", "right"]].set_visible(False)


def plot_cont(ax, full_vals, samp_vals, title, p):
    ax.hist(full_vals, bins=30, density=True, alpha=0.55, color=BLUE,  label=f"Full (N={len(df_valid):,})")
    ax.hist(samp_vals, bins=30, density=True, alpha=0.55, color=CORAL, label=f"Sample N={N_SAMPLE}")
    ax.set_ylabel("Density")
    flag = " !" if p < 0.05 else ""
    ax.set_title(f"{title}  (KS p={p}){flag}", pad=6)
    ax.legend(loc="upper right", framealpha=0.6)
    ax.spines[["top", "right"]].set_visible(False)


positions = [(i // 3, i % 3) for i in range(12)]

for idx, (col, name, lbls) in enumerate(cat_checks):
    r, c = positions[idx]
    ax = fig.add_subplot(gs[r, c])
    tbl = cat_tbls[col]
    p   = results_summary[idx]["p_value"]
    plot_cat(ax, tbl, name, p)

for idx, (col, name) in enumerate(cont_checks):
    r, c = positions[len(cat_checks) + idx]
    ax = fig.add_subplot(gs[r, c])
    p  = results_summary[len(cat_checks) + idx]["p_value"]
    f_vals = (np.log1p(df_valid[col].dropna().values) if "income" in col
              else df_valid[col].dropna().values)
    s_vals = (np.log1p(sample[col].dropna().values)   if "income" in col
              else sample[col].dropna().values)
    plot_cont(ax, f_vals, s_vals, name + (" (log)" if "income" in col else ""), p)

# Last panel: sampling note
ax_note = fig.add_subplot(gs[3, 2])
ax_note.axis("off")
ax_note.text(0.05, 0.75,
             f"Sampling parameters\n  N = {N_SAMPLE}\n  random_state = {RANDOM_STATE}\n"
             f"  Full valid N = {len(df_valid):,}",
             transform=ax_note.transAxes, fontsize=9, va="top")
warnings_n = sum(1 for r in results_summary if r["warning"] == "Yes")
color = "crimson" if warnings_n else "darkgreen"
ax_note.text(0.05, 0.38,
             f"Test summary\n  {len(results_summary)} dimensions checked\n"
             f"  p<0.05 flags: {warnings_n}",
             transform=ax_note.transAxes, fontsize=9, va="top", color=color)

fig.suptitle(
    f"B3a Sampling Validation: N={N_SAMPLE} vs Full Sample (N={len(df_valid):,})",
    fontsize=13, y=1.01
)
plt.savefig(f"{OUT}/fig_b3a_sampling.png", dpi=150, bbox_inches="tight")
plt.close()
print(f"Saved: {OUT}/fig_b3a_sampling.png")

# -- 7. Final summary ---------------------------------------------------------
print("\n" + "="*60)
print("Summary Table")
print("="*60)
print(summary_df.to_string(index=False))

if warnings_n == 0:
    print(f"\n  All {len(results_summary)} dimensions p>=0.05. Sample is representative.")
else:
    print(f"\n  {warnings_n} dimension(s) flagged p<0.05. Record deviations (do not re-sample).")
print("\nDone.")
