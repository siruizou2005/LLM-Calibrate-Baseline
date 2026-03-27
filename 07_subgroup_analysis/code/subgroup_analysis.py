"""
Subgroup Analysis of LLM Simulation Results
============================================
Post-processes existing LLM prediction CSVs to identify which demographic
subgroups the model performs poorly on and where the main gaps are.

No new LLM calls are made — only analysis of existing output files.

Packaged-copy convention in this folder:
  - upstream benchmark inputs live under ./inputs/
  - subgroup analysis results are written to ./outputs/

Sections:
  A  Load & prepare 2D data
  B  2D T1 subgroup metrics (JSD / accuracy / bias)
  C  2D T2 consumption subgroup metrics
  D  2D direction test by subgroup
  E  2D cross-model JSD by subgroup
  F  2D OLS vs LLM heterogeneity comparison
  G  2D figures
  H  Load & prepare 2B data
  I  2B T1/T2 subgroup metrics
  J  2B cross-model JSD by subgroup
  K  2B figures
"""

import matplotlib
matplotlib.use("Agg")

import json
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from pathlib import Path
from scipy.spatial.distance import jensenshannon
from scipy.stats import spearmanr

warnings.filterwarnings("ignore")

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 150,
})

# ══ Constants & Paths ══════════════════════════════════════════════════════════

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "inputs"
OUT   = ROOT / "outputs"

# 2D inputs
D2_SAMPLE   = INPUT / "2D/LLM/rerun_2026-03-25/b3a_2d_sample.csv"
D2_T1_PRED  = INPUT / "2D/LLM/rerun_2026-03-25/b3a_2d_predictions.csv"
D2_T2_CONS  = INPUT / "2D/LLM/rerun_2026-03-25/b3a_2d_t2_consumption.csv"
D2_MC_ROOT  = INPUT / "2D/LLM/model_comparison"
D2_HETERO   = INPUT / "2D/table_2d3_heterogeneity.csv"
D2_BASELINE = INPUT / "2D/table_2d_baseline_comparison.csv"

# 2B inputs
B2_SAMPLE   = INPUT / "2B/LLM_500/b3a_sample_500.csv"
B2_T1_PRED  = INPUT / "2B/LLM_500/b3a_t1_predictions.csv"
B2_T2_CONS  = INPUT / "2B/LLM_500/b3a_t2_consumption.csv"
B2_MC_ROOT  = INPUT / "2B/model_compare"
B2_MC_SAMP  = INPUT / "2B/LLM/b3a_sample_200.csv"
B2_BASELINE = INPUT / "2B/table_2b4_baseline_comparison.csv"

MODELS_2D = [
    "gemini-3-flash-preview", "gemini-2.5-flash", "gemini-2.5-pro",
    "claude-sonnet-4-6", "claude-haiku-4-5-20251001",
    "gpt-4.1", "gpt-4o-mini", "deepseek-chat",
]
MODELS_2B = [
    "gemini-3-flash-preview_en", "gemini-2.5-flash_en", "gemini-2.5-pro_en",
    "claude-sonnet-4-6_en", "claude-haiku-4-5-20251001_en",
    "gpt-4.1_en", "gpt-4o-mini_en",
    "deepseek-chat_en", "deepseek-chat_cn",
]

LIKERT_SCALE  = [1, 2, 3, 4, 5]
LIKERT_VARS   = ["h5103", "h5104", "h5105"]
CONSUMP_CATS  = ["food", "resident", "travel", "educ", "medical", "other"]
MIN_N         = 10
MIN_N_DIR     = 15   # per group (treated or control) for direction test

# ══ Helper: Demographics Binning ═══════════════════════════════════════════════

def bin_demographics(df: pd.DataFrame, section: str) -> dict:
    """Add binned subgroup columns to df in-place.
    section: '2D' uses _17 variables; '2B' uses _19 variables.
    Returns DIMS dict: {dim_name: (col_name, ordered_vals)}.
    """
    suf = "_17" if section == "2D" else "_19"
    rural_col = f"rural{suf}" if section == "2D" else "rural"

    dims = {}

    # ── Income quintiles
    inc_col = f"total_income{suf}"
    if inc_col in df.columns:
        vals = df[inc_col].dropna()
        _, bins = pd.qcut(vals, 5, retbins=True, duplicates="drop")
        df["income_q"] = pd.cut(
            df[inc_col], bins=bins, labels=["Q1","Q2","Q3","Q4","Q5"],
            include_lowest=True
        ).astype(str)
        df.loc[df[inc_col].isna(), "income_q"] = np.nan
        dims["income_q"] = ("income_q", ["Q1","Q2","Q3","Q4","Q5"])

    # ── Asset quartiles
    ast_col = f"total_asset{suf}"
    if ast_col in df.columns:
        vals = df[ast_col].dropna()
        _, bins = pd.qcut(vals, 4, retbins=True, duplicates="drop")
        df["asset_q"] = pd.cut(
            df[ast_col], bins=bins, labels=["Q1","Q2","Q3","Q4"],
            include_lowest=True
        ).astype(str)
        df.loc[df[ast_col].isna(), "asset_q"] = np.nan
        dims["asset_q"] = ("asset_q", ["Q1","Q2","Q3","Q4"])

    # ── Urban / Rural
    if rural_col in df.columns:
        df["urban_rural"] = df[rural_col].map({0: "Urban", 1: "Rural"})
        dims["urban_rural"] = ("urban_rural", ["Urban","Rural"])

    # ── Region
    if "region" in df.columns:
        df["region_grp"] = df["region"].map(
            {1: "East", 2: "Central", 3: "West", 4: "Northeast"}
        )
        dims["region_grp"] = ("region_grp", ["East","Central","West","Northeast"])

    # ── Education
    edu_col = f"edu{suf}"
    if edu_col in df.columns:
        def _edu(v):
            if pd.isna(v): return np.nan
            v = int(v)
            if v <= 2: return "Primary-"
            if v <= 4: return "Middle"
            if v <= 6: return "High/Voc"
            return "College+"
        df["edu_grp"] = df[edu_col].apply(_edu)
        dims["edu_grp"] = ("edu_grp", ["Primary-","Middle","High/Voc","College+"])

    # ── Age group
    age_col = f"age{suf}"
    if age_col in df.columns:
        df["age_grp"] = pd.cut(
            df[age_col], bins=[-np.inf, 39, 59, np.inf],
            labels=["<40","40-59","60+"]
        ).astype(str)
        df.loc[df[age_col].isna(), "age_grp"] = np.nan
        dims["age_grp"] = ("age_grp", ["<40","40-59","60+"])

    # ── Gender
    sex_col = f"sex{suf}"
    if sex_col in df.columns:
        df["gender"] = df[sex_col].map({1: "Male", 2: "Female"})
        dims["gender"] = ("gender", ["Male","Female"])

    # ── City tier
    if "city_level" in df.columns:
        df["city_tier"] = df["city_level"].map(
            {1: "Tier-1", 2: "Tier-2", 3: "Tier-3+"}
        )
        dims["city_tier"] = ("city_tier", ["Tier-1","Tier-2","Tier-3+"])

    # ── Risk preference
    rp_col = "h3104"
    if rp_col in df.columns:
        df["risk_pref"] = df[rp_col].apply(
            lambda v: "Tolerant" if pd.notna(v) and int(v) <= 3 else
                      ("Averse"  if pd.notna(v) else np.nan)
        )
        dims["risk_pref"] = ("risk_pref", ["Tolerant","Averse"])

    return dims


# ══ Helper: Metrics ════════════════════════════════════════════════════════════

def compute_jsd(true_s: pd.Series, pred_s: pd.Series) -> float:
    """JSD (squared) between two integer Likert series aligned on LIKERT_SCALE."""
    if len(true_s) < MIN_N:
        return np.nan
    p = np.array([np.sum(true_s == v) for v in LIKERT_SCALE], dtype=float)
    q = np.array([np.sum(pred_s == v) for v in LIKERT_SCALE], dtype=float)
    p /= p.sum() if p.sum() > 0 else 1
    q /= q.sum() if q.sum() > 0 else 1
    return float(jensenshannon(p, q) ** 2)


def compute_t1_subgroup(df: pd.DataFrame, dim_col: str) -> pd.DataFrame:
    """Compute T1 metrics per (dim_val, variable).
    df must have {var}_true and {var}_pred columns plus dim_col.
    """
    rows = []
    for gval, gdf in df.groupby(dim_col, dropna=True):
        for var in LIKERT_VARS:
            tc = f"{var}_true"
            pc = f"{var}_pred"
            if tc not in df.columns or pc not in df.columns:
                continue
            sub = gdf[[tc, pc]].dropna()
            n = len(sub)
            if n < MIN_N:
                continue
            t = sub[tc].astype(int)
            p = sub[pc].astype(int)
            bias = float((p - t).mean())
            spearman_r = spearmanr(t, p).statistic if n >= 3 else np.nan
            rows.append({
                "subgroup_dim": dim_col,
                "subgroup_val": gval,
                "variable": var,
                "n": n,
                "JSD": compute_jsd(t, p),
                "Accuracy": float((t == p).mean()),
                "MAE": float((t - p).abs().mean()),
                "mean_bias": bias,
                "spearman_rho": spearman_r,
            })
    return pd.DataFrame(rows)


def compute_t2_subgroup(df: pd.DataFrame, dim_col: str) -> pd.DataFrame:
    """Compute T2 consumption metrics per (dim_val, category)."""
    rows = []
    for gval, gdf in df.groupby(dim_col, dropna=True):
        n = len(gdf)
        if n < MIN_N:
            continue
        # portfolio JSD on average share vector
        true_vec = np.array([gdf[f"{c}_true_pct"].mean() for c in CONSUMP_CATS])
        pred_vec = np.array([gdf[f"{c}_pred"].mean()     for c in CONSUMP_CATS])
        # normalize (they may not exactly sum to 1)
        true_vec = true_vec / true_vec.sum() if true_vec.sum() > 0 else true_vec
        pred_vec = pred_vec / pred_vec.sum() if pred_vec.sum() > 0 else pred_vec
        port_jsd = float(jensenshannon(true_vec, pred_vec) ** 2)

        for cat in CONSUMP_CATS:
            t = gdf[f"{cat}_true_pct"]
            p = gdf[f"{cat}_pred"]
            diff = p - t
            rows.append({
                "subgroup_dim": dim_col,
                "subgroup_val": gval,
                "category": cat,
                "n": n,
                "MAE_ppt": float(diff.abs().mean()),
                "bias_ppt": float(diff.mean()),
                "RMSE": float(np.sqrt((diff**2).mean())),
                "portfolio_JSD": port_jsd,
            })
    return pd.DataFrame(rows)


def compute_direction_subgroup(df: pd.DataFrame, dim_col: str) -> pd.DataFrame:
    """Compute direction accuracy per (dim_val, variable, shock_group).
    Requires 'shock_group' and 'is_treated' (or derived from shock_group != 'control').
    """
    if "shock_group" not in df.columns:
        return pd.DataFrame()

    df = df.copy()
    df["is_treated_flag"] = (df["shock_group"] != "control").astype(int)

    rows = []
    for gval, gdf in df.groupby(dim_col, dropna=True):
        ctrl = gdf[gdf["is_treated_flag"] == 0]
        if len(ctrl) < MIN_N_DIR:
            continue
        for shock in gdf["shock_group"].unique():
            if shock == "control":
                continue
            treated = gdf[gdf["shock_group"] == shock]
            if len(treated) < MIN_N_DIR:
                warn_n = True
            else:
                warn_n = False
            for var in LIKERT_VARS:
                tc = f"{var}_true"
                pc = f"{var}_pred"
                if tc not in df.columns:
                    continue
                ctrl_sub  = ctrl[[tc, pc]].dropna()
                treat_sub = treated[[tc, pc]].dropna()
                if len(ctrl_sub) < 2 or len(treat_sub) < 2:
                    continue
                true_delta = float(treat_sub[tc].mean() - ctrl_sub[tc].mean())
                llm_delta  = float(treat_sub[pc].mean() - ctrl_sub[pc].mean())
                if true_delta == 0:
                    dir_correct = np.nan
                else:
                    dir_correct = int(np.sign(true_delta) == np.sign(llm_delta))
                rows.append({
                    "subgroup_dim": dim_col,
                    "subgroup_val": gval,
                    "variable": var,
                    "shock_group": shock,
                    "true_delta": round(true_delta, 4),
                    "llm_delta": round(llm_delta, 4),
                    "direction_correct": dir_correct,
                    "n_treated": len(treat_sub),
                    "n_control": len(ctrl_sub),
                    "warn_small_n": warn_n,
                })
    return pd.DataFrame(rows)


def compute_cross_model_t1(mc_root: Path, sample_df: pd.DataFrame,
                            dim_col: str, models: list,
                            section: str, join_key: str) -> pd.DataFrame:
    """Compute T1 JSD per model × subgroup_val for a given dimension."""
    all_rows = []
    pred_fname = "b3a_2d_predictions.csv" if section == "2D" else "t1_predictions.csv"
    for model in models:
        pred_path = mc_root / model / pred_fname
        if not pred_path.exists():
            continue
        pred = pd.read_csv(pred_path)
        merged = pred.merge(sample_df[[join_key, dim_col]], on=join_key, how="left")
        metrics = compute_t1_subgroup(merged, dim_col)
        if metrics.empty:
            continue
        metrics["model"] = model
        all_rows.append(metrics[["model","subgroup_dim","subgroup_val","variable","n","JSD","Accuracy","mean_bias"]])
    return pd.concat(all_rows, ignore_index=True) if all_rows else pd.DataFrame()


# ══ Section A: Load & Prepare 2D Data ══════════════════════════════════════════

def load_2d():
    sample = pd.read_csv(D2_SAMPLE)
    t1     = pd.read_csv(D2_T1_PRED)
    t2     = pd.read_csv(D2_T2_CONS)

    dims_2d = bin_demographics(sample, "2D")

    # Merge T1 with demographics (join on sample_index)
    demo_cols = ["sample_index"] + [v[0] for v in dims_2d.values()]
    t1_merged = t1.merge(sample[demo_cols + ["shock_group"]], on="sample_index", how="left")

    # Merge T2 with demographics
    t2_merged = t2.merge(sample[demo_cols], on="sample_index", how="left")

    return sample, t1_merged, t2_merged, dims_2d


# ══ Section H: Load & Prepare 2B Data ══════════════════════════════════════════

def load_2b():
    sample = pd.read_csv(B2_SAMPLE)
    t1     = pd.read_csv(B2_T1_PRED)
    t2     = pd.read_csv(B2_T2_CONS)

    dims_2b = bin_demographics(sample, "2B")

    demo_cols = ["hhid"] + [v[0] for v in dims_2b.values()]
    t1_merged = t1.merge(sample[demo_cols], on="hhid", how="left")
    t2_merged = t2.merge(sample[demo_cols], on="hhid", how="left")

    return sample, t1_merged, t2_merged, dims_2b


# ══ Figure helpers ══════════════════════════════════════════════════════════════

def _save(fig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path.relative_to(ROOT)}")


def plot_jsd_heatmap(metrics_df: pd.DataFrame, dim_col: str,
                     section: str, out_dir: Path):
    """Heatmap: rows=variables, cols=subgroup_vals, color=JSD."""
    sub = metrics_df[metrics_df["subgroup_dim"] == dim_col]
    if sub.empty:
        return
    pivot = sub.pivot_table(index="variable", columns="subgroup_val",
                            values="JSD", aggfunc="mean")
    # Keep variable row order
    for v in LIKERT_VARS:
        if v not in pivot.index:
            pivot.loc[v] = np.nan
    pivot = pivot.loc[[v for v in LIKERT_VARS if v in pivot.index]]

    fig, ax = plt.subplots(figsize=(max(5, len(pivot.columns)*1.2 + 1), 3))
    sns.heatmap(pivot, ax=ax, annot=True, fmt=".3f",
                cmap="YlOrRd", vmin=0, vmax=0.9,
                linewidths=0.5, cbar_kws={"label": "JSD"})
    ax.set_title(f"{section} T1 — JSD by {dim_col}", fontsize=11)
    ax.set_xlabel("")
    ax.set_ylabel("")
    _save(fig, out_dir / f"fig_{section.lower()}_jsd_heatmap_{dim_col}.png")


def plot_bias_heatmap(metrics_df: pd.DataFrame, dim_col: str,
                      section: str, out_dir: Path):
    """Heatmap of mean_bias (signed, diverging color)."""
    sub = metrics_df[metrics_df["subgroup_dim"] == dim_col]
    if sub.empty:
        return
    pivot = sub.pivot_table(index="variable", columns="subgroup_val",
                            values="mean_bias", aggfunc="mean")
    for v in LIKERT_VARS:
        if v not in pivot.index:
            pivot.loc[v] = np.nan
    pivot = pivot.loc[[v for v in LIKERT_VARS if v in pivot.index]]

    absmax = pivot.abs().max().max()
    absmax = absmax if not np.isnan(absmax) else 1.0

    fig, ax = plt.subplots(figsize=(max(5, len(pivot.columns)*1.2 + 1), 3))
    sns.heatmap(pivot, ax=ax, annot=True, fmt=".3f",
                cmap="RdBu_r", center=0,
                vmin=-absmax, vmax=absmax,
                linewidths=0.5, cbar_kws={"label": "mean_bias (pred-true)"})
    ax.set_title(f"{section} T1 — Bias (pred−true) by {dim_col}", fontsize=11)
    ax.set_xlabel("")
    ax.set_ylabel("")
    _save(fig, out_dir / f"fig_{section.lower()}_bias_heatmap_{dim_col}.png")


def plot_jsd_bar_with_ref(metrics_df: pd.DataFrame, dim_col: str,
                           ordered_vals: list, b1b2_df: pd.DataFrame,
                           section: str, out_dir: Path,
                           suffix: str = ""):
    """Bar chart: LLM JSD per subgroup_val × variable, with B1/B2 reference lines."""
    sub = metrics_df[metrics_df["subgroup_dim"] == dim_col]
    if sub.empty:
        return

    vars_present = [v for v in LIKERT_VARS if v in sub["variable"].values]
    if not vars_present:
        return

    n_vars = len(vars_present)
    fig, axes = plt.subplots(1, n_vars, figsize=(4.5*n_vars, 4), sharey=False)
    if n_vars == 1:
        axes = [axes]

    colors = plt.cm.tab10.colors

    for ax, var in zip(axes, vars_present):
        sub_var = sub[sub["variable"] == var]
        vals = [v for v in ordered_vals if v in sub_var["subgroup_val"].values]
        jsds = [sub_var[sub_var["subgroup_val"]==v]["JSD"].values[0]
                if len(sub_var[sub_var["subgroup_val"]==v]) > 0 else np.nan
                for v in vals]
        ns   = [int(sub_var[sub_var["subgroup_val"]==v]["n"].values[0])
                if len(sub_var[sub_var["subgroup_val"]==v]) > 0 else 0
                for v in vals]

        x = np.arange(len(vals))
        bars = ax.bar(x, jsds, color=colors[:len(vals)], alpha=0.8, width=0.6)
        for bar, n_val in zip(bars, ns):
            ax.text(bar.get_x() + bar.get_width()/2,
                    bar.get_height() + 0.01, f"n={n_val}",
                    ha="center", va="bottom", fontsize=7)

        # B1/B2 reference lines (aggregate, labeled once)
        if b1b2_df is not None and not b1b2_df.empty:
            b1_vals = b1b2_df[b1b2_df["target"] == var]["B1_JSD"].values if "target" in b1b2_df.columns else b1b2_df[b1b2_df["Target"] == var]["B1_JSD"].values
            b2_vals = b1b2_df[b1b2_df["target"] == var]["B2_JSD"].values if "target" in b1b2_df.columns else b1b2_df[b1b2_df["Target"] == var]["B2_JSD"].values
            if len(b1_vals):
                ax.axhline(b1_vals.mean(), color="navy", linestyle="--",
                           linewidth=1.2, alpha=0.7, label="B1 agg.")
            if len(b2_vals):
                ax.axhline(b2_vals.mean(), color="darkgreen", linestyle="-.",
                           linewidth=1.2, alpha=0.7, label="B2 agg.")
            ax.legend(fontsize=7, frameon=False)

        ax.set_xticks(x)
        ax.set_xticklabels(vals, rotation=30, ha="right", fontsize=8)
        ax.set_title(var, fontsize=10)
        ax.set_ylabel("JSD" if ax == axes[0] else "")
        ax.set_ylim(bottom=0)

    fig.suptitle(f"{section} T1 JSD — by {dim_col}", fontsize=12, y=1.02)
    fig.tight_layout()
    fname = f"fig_{section.lower()}_jsd_bar_{dim_col}{suffix}.png"
    _save(fig, out_dir / fname)


def plot_direction_heatmap(dir_df: pd.DataFrame, dim_col: str,
                            section: str, out_dir: Path):
    """Heatmap: direction_correct by (variable, shock_group), faceted by subgroup_val."""
    sub = dir_df[dir_df["subgroup_dim"] == dim_col]
    if sub.empty:
        return

    gvals = sub["subgroup_val"].unique()
    shocks = [s for s in ["disaster","illness","manmade","econ"] if s in sub["shock_group"].values]
    if not shocks:
        return

    n_g = len(gvals)
    fig, axes = plt.subplots(1, n_g, figsize=(3.5*n_g, 3.5), sharey=True)
    if n_g == 1:
        axes = [axes]

    for ax, gval in zip(axes, gvals):
        sub_g = sub[sub["subgroup_val"] == gval]
        pivot = sub_g.pivot_table(
            index="variable", columns="shock_group",
            values="direction_correct", aggfunc="mean"
        )
        pivot = pivot.reindex(index=LIKERT_VARS,
                              columns=[s for s in shocks if s in pivot.columns])
        sns.heatmap(pivot, ax=ax, annot=True, fmt=".0f",
                    cmap="RdYlGn", vmin=0, vmax=1,
                    linewidths=0.5, cbar=False)
        ax.set_title(str(gval), fontsize=9)
        ax.set_xlabel("")
        ax.set_ylabel("" if ax != axes[0] else "variable")

    fig.suptitle(f"{section} Direction Correct — by {dim_col}", fontsize=11, y=1.02)
    fig.tight_layout()
    _save(fig, out_dir / f"fig_{section.lower()}_direction_heatmap_{dim_col}.png")


def plot_consumption_error(t2_df: pd.DataFrame, dim_col: str,
                            ordered_vals: list, section: str, out_dir: Path):
    """Grouped bar: consumption MAE_ppt by category × subgroup_val."""
    sub = t2_df[t2_df["subgroup_dim"] == dim_col]
    if sub.empty:
        return

    pivot = sub.pivot_table(
        index="category", columns="subgroup_val",
        values="MAE_ppt", aggfunc="mean"
    )
    pivot = pivot.reindex(index=CONSUMP_CATS,
                          columns=[v for v in ordered_vals if v in pivot.columns])

    fig, ax = plt.subplots(figsize=(9, 4))
    x = np.arange(len(CONSUMP_CATS))
    n_groups = len(pivot.columns)
    width = 0.8 / max(n_groups, 1)

    colors = plt.cm.tab10.colors
    for i, col in enumerate(pivot.columns):
        offset = (i - n_groups/2 + 0.5) * width
        ax.bar(x + offset, pivot[col].values, width=width*0.9,
               label=str(col), color=colors[i % len(colors)], alpha=0.8)

    ax.set_xticks(x)
    ax.set_xticklabels(CONSUMP_CATS, rotation=20, ha="right")
    ax.set_ylabel("MAE (ppt)")
    ax.set_title(f"{section} T2 Consumption Error — by {dim_col}", fontsize=11)
    ax.legend(title=dim_col, fontsize=8, frameon=False)
    fig.tight_layout()
    _save(fig, out_dir / f"fig_{section.lower()}_t2_consumption_error_{dim_col}.png")


def plot_cross_model(cross_df: pd.DataFrame, dim_col: str,
                     ordered_vals: list, section: str, out_dir: Path):
    """Line chart: JSD across subgroup_vals, one line per model, 3 panels (variables)."""
    sub = cross_df[cross_df["subgroup_dim"] == dim_col]
    if sub.empty:
        return

    vars_p = [v for v in LIKERT_VARS if v in sub["variable"].values]
    fig, axes = plt.subplots(1, len(vars_p), figsize=(4.5*len(vars_p), 4), sharey=False)
    if len(vars_p) == 1:
        axes = [axes]

    cmap = plt.cm.tab10
    models = sub["model"].unique()

    for ax, var in zip(axes, vars_p):
        sub_v = sub[sub["variable"] == var]
        for i, model in enumerate(models):
            sub_m = sub_v[sub_v["model"] == model]
            x_vals = [v for v in ordered_vals if v in sub_m["subgroup_val"].values]
            y_vals = [sub_m[sub_m["subgroup_val"]==v]["JSD"].values[0]
                      if len(sub_m[sub_m["subgroup_val"]==v]) else np.nan
                      for v in x_vals]
            short = model.split("-")[0].capitalize() + "-" + model.split("-")[1] if "-" in model else model[:10]
            ax.plot(x_vals, y_vals, marker="o", markersize=4,
                    color=cmap(i % 10), label=short, alpha=0.85, linewidth=1.2)
        ax.set_title(var, fontsize=10)
        ax.set_xlabel(dim_col)
        ax.set_ylabel("JSD" if ax == axes[0] else "")
        ax.tick_params(axis="x", labelrotation=25)
        ax.set_ylim(bottom=0)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", fontsize=7,
               frameon=False, bbox_to_anchor=(1.0, 1.0))
    fig.suptitle(f"{section} Cross-Model JSD — by {dim_col}", fontsize=12, y=1.02)
    fig.tight_layout()
    _save(fig, out_dir / f"fig_{section.lower()}_cross_model_{dim_col}.png")


def plot_ols_vs_llm(ols_df: pd.DataFrame, section: str, out_dir: Path):
    """Coefficient plot: OLS treatment effect vs LLM mean_bias by subgroup."""
    if ols_df.empty:
        return

    groups = ols_df["group"].unique()
    fig, axes = plt.subplots(1, len(groups), figsize=(4.5*len(groups), 4.5), sharey=False)
    if len(groups) == 1:
        axes = [axes]

    for ax, grp in zip(axes, groups):
        sub = ols_df[ols_df["group"] == grp].copy()
        sub = sub.sort_values("group_val")
        x = np.arange(len(sub))

        # OLS side (left axis)
        ax.errorbar(x - 0.15, sub["OLS_coef"], yerr=1.96*sub["OLS_se"],
                    fmt="o", color="steelblue", label="OLS coef ±1.96SE",
                    capsize=3, markersize=5)

        # LLM bias (right axis)
        ax2 = ax.twinx()
        ax2.bar(x + 0.15, sub["LLM_mean_bias"], width=0.25,
                color="tomato", alpha=0.6, label="LLM bias")
        ax2.set_ylabel("LLM mean bias", color="tomato", fontsize=8)
        ax2.tick_params(axis="y", labelcolor="tomato")
        ax2.axhline(0, color="tomato", linestyle=":", linewidth=0.8)

        ax.axhline(0, color="steelblue", linestyle=":", linewidth=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(sub["group_val"].values, rotation=25, ha="right")
        ax.set_ylabel("OLS treatment effect", color="steelblue", fontsize=8)
        ax.tick_params(axis="y", labelcolor="steelblue")
        ax.set_title(grp, fontsize=10)

        # Combine legends
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1+h2, l1+l2, fontsize=7, frameon=False)

    fig.suptitle(f"{section} OLS vs LLM Heterogeneity — h5104",
                 fontsize=12, y=1.02)
    fig.tight_layout()
    _save(fig, out_dir / f"fig_{section.lower()}_ols_vs_llm_heterogeneity.png")


# ══ Main ═══════════════════════════════════════════════════════════════════════

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cutpoints = {}

    # ──────────────────────────────────────────────────────────────────────────
    # Section A: Load & prepare 2D data
    # ──────────────────────────────────────────────────────────────────────────
    print("\n── Section A: Loading 2D data ──")
    sample_2d, t1_2d, t2_2d, dims_2d = load_2d()
    # Save income/asset quintile cutpoints
    for col, src in [("income_q", "total_income_17"), ("asset_q", "total_asset_17")]:
        if src in sample_2d.columns:
            vals = sample_2d[src].dropna()
            _, bins = pd.qcut(vals, 5 if col=="income_q" else 4,
                              retbins=True, duplicates="drop")
            cutpoints[f"2D_{col}"] = list(bins.round(1))

    # ──────────────────────────────────────────────────────────────────────────
    # Section B: 2D T1 subgroup metrics
    # ──────────────────────────────────────────────────────────────────────────
    print("\n── Section B: 2D T1 subgroup metrics ──")
    t1_metrics_rows = []
    for dim_name, (dim_col, _) in dims_2d.items():
        if dim_col not in t1_2d.columns:
            continue
        rows = compute_t1_subgroup(t1_2d, dim_col)
        if not rows.empty:
            t1_metrics_rows.append(rows)

    df_2d_t1_sub = pd.concat(t1_metrics_rows, ignore_index=True) if t1_metrics_rows else pd.DataFrame()
    out_path = OUT / "2d_t1_subgroup_metrics.csv"
    df_2d_t1_sub.to_csv(out_path, index=False)
    print(f"  Saved: {out_path.relative_to(ROOT)}")

    # ──────────────────────────────────────────────────────────────────────────
    # Section C: 2D T2 subgroup metrics
    # ──────────────────────────────────────────────────────────────────────────
    print("\n── Section C: 2D T2 subgroup metrics ──")
    t2_metrics_rows = []
    for dim_name, (dim_col, _) in dims_2d.items():
        if dim_col not in t2_2d.columns:
            continue
        rows = compute_t2_subgroup(t2_2d, dim_col)
        if not rows.empty:
            t2_metrics_rows.append(rows)

    df_2d_t2_sub = pd.concat(t2_metrics_rows, ignore_index=True) if t2_metrics_rows else pd.DataFrame()
    out_path = OUT / "2d_t2_subgroup_metrics.csv"
    df_2d_t2_sub.to_csv(out_path, index=False)
    print(f"  Saved: {out_path.relative_to(ROOT)}")

    # ──────────────────────────────────────────────────────────────────────────
    # Section D: 2D direction test by subgroup
    # ──────────────────────────────────────────────────────────────────────────
    print("\n── Section D: 2D direction test by subgroup ──")
    dir_rows = []
    for dim_name, (dim_col, _) in dims_2d.items():
        if dim_col not in t1_2d.columns:
            continue
        rows = compute_direction_subgroup(t1_2d, dim_col)
        if not rows.empty:
            dir_rows.append(rows)

    df_2d_dir_sub = pd.concat(dir_rows, ignore_index=True) if dir_rows else pd.DataFrame()
    out_path = OUT / "2d_t1_direction_subgroup.csv"
    df_2d_dir_sub.to_csv(out_path, index=False)
    print(f"  Saved: {out_path.relative_to(ROOT)}")

    # ──────────────────────────────────────────────────────────────────────────
    # Section E: 2D cross-model JSD by subgroup
    # ──────────────────────────────────────────────────────────────────────────
    print("\n── Section E: 2D cross-model JSD ──")
    key_dims_2d = ["income_q", "urban_rural", "edu_grp", "region_grp"]
    demo_cols_2d = ["sample_index"] + [dims_2d[d][0] for d in key_dims_2d if d in dims_2d]
    sample_2d_demo = sample_2d[demo_cols_2d].copy()

    cross_rows_2d = []
    for dim_name in key_dims_2d:
        if dim_name not in dims_2d:
            continue
        dim_col = dims_2d[dim_name][0]
        rows = compute_cross_model_t1(
            D2_MC_ROOT, sample_2d_demo, dim_col, MODELS_2D, "2D", "sample_index"
        )
        if not rows.empty:
            cross_rows_2d.append(rows)

    df_2d_cross = pd.concat(cross_rows_2d, ignore_index=True) if cross_rows_2d else pd.DataFrame()
    out_path = OUT / "2d_cross_model_jsd.csv"
    df_2d_cross.to_csv(out_path, index=False)
    print(f"  Saved: {out_path.relative_to(ROOT)}")

    # ──────────────────────────────────────────────────────────────────────────
    # Section F: 2D LLM vs B1/B2 and OLS vs LLM
    # ──────────────────────────────────────────────────────────────────────────
    print("\n── Section F: 2D vs B1/B2 and OLS comparison ──")

    b1b2_2d = pd.read_csv(D2_BASELINE) if D2_BASELINE.exists() else pd.DataFrame()
    if not b1b2_2d.empty:
        # Rename for consistency
        if "target" not in b1b2_2d.columns and "Target" in b1b2_2d.columns:
            b1b2_2d = b1b2_2d.rename(columns={"Target": "target"})
        b1b2_2d_avg = b1b2_2d.groupby("target")[["B1_JSD","B2_JSD"]].mean().reset_index()

        if not df_2d_t1_sub.empty:
            merged_ref = df_2d_t1_sub.merge(
                b1b2_2d_avg.rename(columns={"target":"variable"}),
                on="variable", how="left"
            )
            merged_ref["delta_vs_B1"] = merged_ref["JSD"] - merged_ref["B1_JSD"]
            merged_ref["delta_vs_B2"] = merged_ref["JSD"] - merged_ref["B2_JSD"]
            out_path = OUT / "2d_subgroup_vs_b1b2.csv"
            merged_ref.to_csv(out_path, index=False)
            print(f"  Saved: {out_path.relative_to(ROOT)}")

    # OLS vs LLM heterogeneity
    ols_rows = []
    if D2_HETERO.exists() and not df_2d_t1_sub.empty and not df_2d_dir_sub.empty:
        ols = pd.read_csv(D2_HETERO)
        # Focus on h5104, illness shock (clearest signal)
        ols_sub = ols[(ols["y_var"] == "h5104") & (ols["treat_var"] == "treat_illness")].copy()

        # Map OLS group names to our subgroup_dim/val
        group_map = {
            "urban_rural": ("urban_rural", {"Urban": "Urban", "Rural": "Rural"}),
            "income_quintile": ("income_q",
                {"Q1":"Q1","Q2":"Q2","Q3":"Q3","Q4":"Q4","Q5":"Q5"}),
        }
        for ols_grp, (llm_dim, val_map) in group_map.items():
            ols_g = ols_sub[ols_sub["group"] == ols_grp]
            if ols_g.empty:
                continue
            for _, row in ols_g.iterrows():
                mapped_val = val_map.get(str(row["group_val"]))
                if mapped_val is None:
                    continue
                llm_row = df_2d_t1_sub[
                    (df_2d_t1_sub["subgroup_dim"] == llm_dim) &
                    (df_2d_t1_sub["subgroup_val"] == mapped_val) &
                    (df_2d_t1_sub["variable"] == "h5104")
                ]
                dir_row = df_2d_dir_sub[
                    (df_2d_dir_sub["subgroup_dim"] == llm_dim) &
                    (df_2d_dir_sub["subgroup_val"] == mapped_val) &
                    (df_2d_dir_sub["variable"] == "h5104") &
                    (df_2d_dir_sub["shock_group"] == "illness")
                ] if not df_2d_dir_sub.empty else pd.DataFrame()

                ols_rows.append({
                    "group": ols_grp,
                    "group_val": mapped_val,
                    "OLS_coef": row["coef"],
                    "OLS_se": row["se"],
                    "OLS_sig": row.get("sig",""),
                    "LLM_mean_bias": llm_row["mean_bias"].values[0] if len(llm_row) else np.nan,
                    "LLM_JSD": llm_row["JSD"].values[0] if len(llm_row) else np.nan,
                    "direction_correct": dir_row["direction_correct"].values[0] if len(dir_row) else np.nan,
                })

    df_2d_ols_llm = pd.DataFrame(ols_rows)
    out_path = OUT / "2d_ols_vs_llm_heterogeneity.csv"
    df_2d_ols_llm.to_csv(out_path, index=False)
    print(f"  Saved: {out_path.relative_to(ROOT)}")

    # Hardest subgroups
    if not df_2d_t1_sub.empty:
        hardest = df_2d_t1_sub.nlargest(15, "JSD")
        hardest.to_csv(OUT / "2d_hardest_subgroups.csv", index=False)
        print(f"  Saved: {(OUT / '2d_hardest_subgroups.csv').relative_to(ROOT)}")

    # ──────────────────────────────────────────────────────────────────────────
    # Section G: 2D Figures
    # ──────────────────────────────────────────────────────────────────────────
    print("\n── Section G: 2D figures ──")
    b1b2_ref_2d = b1b2_2d_avg if not b1b2_2d.empty else None

    for dim_name, (dim_col, ordered_vals) in dims_2d.items():
        if df_2d_t1_sub.empty:
            break
        plot_jsd_heatmap(df_2d_t1_sub, dim_col, "2D", OUT)
        plot_bias_heatmap(df_2d_t1_sub, dim_col, "2D", OUT)
        plot_jsd_bar_with_ref(df_2d_t1_sub, dim_col, ordered_vals,
                               b1b2_ref_2d, "2D", OUT)

    if not df_2d_dir_sub.empty:
        for dim_name, (dim_col, _) in dims_2d.items():
            plot_direction_heatmap(df_2d_dir_sub, dim_col, "2D", OUT)

    if not df_2d_t2_sub.empty:
        for dim_name in ["income_q", "urban_rural"]:
            if dim_name in dims_2d:
                dim_col, ordered_vals = dims_2d[dim_name]
                plot_consumption_error(df_2d_t2_sub, dim_col, ordered_vals, "2D", OUT)

    if not df_2d_cross.empty:
        for dim_name in key_dims_2d:
            if dim_name in dims_2d:
                dim_col, ordered_vals = dims_2d[dim_name]
                plot_cross_model(df_2d_cross, dim_col, ordered_vals, "2D", OUT)

    if not df_2d_ols_llm.empty:
        plot_ols_vs_llm(df_2d_ols_llm, "2D", OUT)

    # ──────────────────────────────────────────────────────────────────────────
    # Section H: Load & prepare 2B data
    # ──────────────────────────────────────────────────────────────────────────
    print("\n── Section H: Loading 2B data ──")
    sample_2b, t1_2b, t2_2b, dims_2b = load_2b()
    for col, src in [("income_q","total_income_19"),("asset_q","total_asset_19")]:
        if src in sample_2b.columns:
            vals = sample_2b[src].dropna()
            _, bins = pd.qcut(vals, 5 if col=="income_q" else 4,
                              retbins=True, duplicates="drop")
            cutpoints[f"2B_{col}"] = list(bins.round(1))

    # ──────────────────────────────────────────────────────────────────────────
    # Section I: 2B T1/T2 subgroup metrics
    # ──────────────────────────────────────────────────────────────────────────
    print("\n── Section I: 2B subgroup metrics ──")
    t1_rows_2b = []
    t2_rows_2b = []
    for dim_name, (dim_col, _) in dims_2b.items():
        if dim_col in t1_2b.columns:
            r = compute_t1_subgroup(t1_2b, dim_col)
            if not r.empty:
                t1_rows_2b.append(r)
        if dim_col in t2_2b.columns:
            r = compute_t2_subgroup(t2_2b, dim_col)
            if not r.empty:
                t2_rows_2b.append(r)

    df_2b_t1_sub = pd.concat(t1_rows_2b, ignore_index=True) if t1_rows_2b else pd.DataFrame()
    df_2b_t2_sub = pd.concat(t2_rows_2b, ignore_index=True) if t2_rows_2b else pd.DataFrame()
    df_2b_t1_sub.to_csv(OUT / "2b_t1_subgroup_metrics.csv", index=False)
    df_2b_t2_sub.to_csv(OUT / "2b_t2_subgroup_metrics.csv", index=False)
    print(f"  Saved: {(OUT / '2b_t1_subgroup_metrics.csv').relative_to(ROOT)}")
    print(f"  Saved: {(OUT / '2b_t2_subgroup_metrics.csv').relative_to(ROOT)}")

    if not df_2b_t1_sub.empty:
        hardest_2b = df_2b_t1_sub.nlargest(15, "JSD")
        hardest_2b.to_csv(OUT / "2b_hardest_subgroups.csv", index=False)
        print(f"  Saved: {(OUT / '2b_hardest_subgroups.csv').relative_to(ROOT)}")

    # 2B vs B1/B2
    b1b2_2b = pd.read_csv(B2_BASELINE) if B2_BASELINE.exists() else pd.DataFrame()
    if not b1b2_2b.empty and not df_2b_t1_sub.empty:
        if "Target" in b1b2_2b.columns:
            b1b2_2b = b1b2_2b.rename(columns={"Target": "variable"})
        merged_2b = df_2b_t1_sub.merge(b1b2_2b[["variable","B1_JSD","B2_JSD"]],
                                        on="variable", how="left")
        merged_2b["delta_vs_B1"] = merged_2b["JSD"] - merged_2b["B1_JSD"]
        merged_2b.to_csv(OUT / "2b_subgroup_vs_b1b2.csv", index=False)
        print(f"  Saved: {(OUT / '2b_subgroup_vs_b1b2.csv').relative_to(ROOT)}")

    # ──────────────────────────────────────────────────────────────────────────
    # Section J: 2B cross-model JSD
    # ──────────────────────────────────────────────────────────────────────────
    print("\n── Section J: 2B cross-model JSD ──")
    if B2_MC_SAMP.exists():
        sample_200 = pd.read_csv(B2_MC_SAMP)
        dims_200 = bin_demographics(sample_200, "2B")
        key_dims_2b = ["income_q", "urban_rural", "edu_grp", "region_grp"]
        demo_cols_200 = ["hhid"] + [dims_200[d][0] for d in key_dims_2b if d in dims_200]
        sample_200_demo = sample_200[demo_cols_200].copy()

        cross_rows_2b = []
        for dim_name in key_dims_2b:
            if dim_name not in dims_200:
                continue
            dim_col = dims_200[dim_name][0]
            rows = compute_cross_model_t1(
                B2_MC_ROOT, sample_200_demo, dim_col, MODELS_2B, "2B", "hhid"
            )
            if not rows.empty:
                cross_rows_2b.append(rows)

        df_2b_cross = pd.concat(cross_rows_2b, ignore_index=True) if cross_rows_2b else pd.DataFrame()
        df_2b_cross.to_csv(OUT / "2b_cross_model_jsd.csv", index=False)
        print(f"  Saved: {(OUT / '2b_cross_model_jsd.csv').relative_to(ROOT)}")
    else:
        df_2b_cross = pd.DataFrame()
        dims_200 = dims_2b

    # ──────────────────────────────────────────────────────────────────────────
    # Section K: 2B Figures
    # ──────────────────────────────────────────────────────────────────────────
    print("\n── Section K: 2B figures ──")
    b1b2_ref_2b = b1b2_2b.rename(columns={"variable":"target"}) if not b1b2_2b.empty else None

    for dim_name, (dim_col, ordered_vals) in dims_2b.items():
        if df_2b_t1_sub.empty:
            break
        plot_jsd_heatmap(df_2b_t1_sub, dim_col, "2B", OUT)
        plot_bias_heatmap(df_2b_t1_sub, dim_col, "2B", OUT)
        plot_jsd_bar_with_ref(df_2b_t1_sub, dim_col, ordered_vals,
                               b1b2_ref_2b, "2B", OUT)

    if not df_2b_t2_sub.empty:
        for dim_name in ["income_q", "urban_rural"]:
            if dim_name in dims_2b:
                dim_col, ordered_vals = dims_2b[dim_name]
                plot_consumption_error(df_2b_t2_sub, dim_col, ordered_vals, "2B", OUT)

    if not df_2b_cross.empty:
        for dim_name in key_dims_2b:
            if dim_name in dims_200:
                dim_col, ordered_vals = dims_200[dim_name]
                plot_cross_model(df_2b_cross, dim_col, ordered_vals, "2B", OUT)

    # ──────────────────────────────────────────────────────────────────────────
    # Save cutpoints
    # ──────────────────────────────────────────────────────────────────────────
    with open(OUT / "cutpoints.json", "w") as f:
        json.dump(cutpoints, f, indent=2)
    print(f"  Saved: {(OUT / 'cutpoints.json').relative_to(ROOT)}")

    print("\n✓ Subgroup analysis complete.")
    print(f"  All outputs in: {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
