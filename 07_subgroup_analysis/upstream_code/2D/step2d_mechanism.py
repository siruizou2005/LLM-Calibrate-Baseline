"""
Step 2D: mechanism validation for post-2017 shocks.

This script studies how different shocks are associated with three ordered
subjective outcomes in CHFS 2019:
    - h5103: overall income-expense balance
    - h5104: perceived income change
    - h5105: perceived consumption change

Key design choices in this revised version:
    1. The control group is a strict no-event group:
       no post-2017 negative shock and no post-2017 windfall.
    2. Shock-specific regressions use single-shock treated households only,
       which avoids mixing the focal shock with simultaneous other shocks.
    3. Ordered-logit results are added as an ordinal-outcome robustness check.
    4. Consumption structure is reported by mutually exclusive shock groups.

All comments are kept in English, as requested.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.formula.api as smf
from statsmodels.miscmodels.ordinal_model import OrderedModel


warnings.filterwarnings("ignore")


# -----------------------------------------------------------------------------
# Paths and plotting defaults
# -----------------------------------------------------------------------------
SCRIPT_PATH = Path(__file__).resolve()
BASE_DIR = next((parent for parent in SCRIPT_PATH.parents if (parent / "Data-panel").exists()), SCRIPT_PATH.parents[2])
DATA_PATH = BASE_DIR / "Data-panel" / "master_panel_tracking.csv"
OUT_DIR = BASE_DIR / "outputs" / "2D"
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "xtick.labelsize": 8,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
    }
)


# -----------------------------------------------------------------------------
# Variable configuration
# -----------------------------------------------------------------------------
TREAT_SPECS = [
    ("treat_disaster", "pure_disaster", "Natural disaster", "#E74C3C", 1),
    ("treat_manmade", "pure_manmade", "Man-made shock", "#E67E22", 2),
    ("treat_illness", "pure_illness", "Serious illness", "#9B59B6", 3),
    ("treat_econ", "pure_econ", "Economic deterioration", "#2C3E50", 4),
]

Y_VARS = ["h5103", "h5104", "h5105"]
Y_LABELS = {
    "h5103": "Overall income-expense balance\n(1 = income far above expenses; 5 = income far below expenses)",
    "h5104": "Perceived income change\n(1 = increased a lot; 5 = decreased a lot)",
    "h5105": "Perceived consumption change\n(1 = increased a lot; 5 = decreased a lot)",
}

FIN17 = ["total_income_17", "total_asset_17", "total_debt_17", "total_consump_17"]
FIN15 = ["total_income_15", "total_asset_15", "total_consump_15"]

X_PRE_17 = [
    "log_total_income_17",
    "log_total_asset_17",
    "log_total_debt_17",
    "log_total_consump_17",
    "h3104",
    "rural_17",
    "age_17",
    "edu_17",
    "region",
]

X_PRE_EXT = X_PRE_17 + [
    "log_total_income_15",
    "log_total_asset_15",
    "log_total_consump_15",
    "log_total_debt_15",
    "risk_15",
]

CONSUMPTION_COMPONENTS = ["food_con", "resident_con", "travel_con", "educ_con", "medical_con"]
CONSUMPTION_LABELS = ["Food", "Housing", "Transport", "Education", "Medical", "Other"]

HET_MIN_OBS = 30
HET_MIN_TREATED = 10
HET_CONDITION_WARN = 1e8


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------
def significance_stars(p_value: float) -> str:
    """Return conventional significance stars."""
    if p_value < 0.01:
        return "***"
    if p_value < 0.05:
        return "**"
    if p_value < 0.10:
        return "*"
    return ""


def make_formula(y_var: str, treat_col: str, x_list: list[str]) -> str:
    """Build a patsy formula with region treated as categorical."""
    x_terms = [f"C({name})" if name == "region" else name for name in x_list]
    return f"{y_var} ~ {treat_col} + " + " + ".join(x_terms)


def pooled_standardized_mean_diff(group_a: pd.Series, group_b: pd.Series) -> float:
    """Compute the standardized mean difference using pooled standard deviation."""
    sd_a = group_a.std(ddof=1)
    sd_b = group_b.std(ddof=1)
    pooled_var = (sd_a ** 2 + sd_b ** 2) / 2
    if pd.isna(pooled_var) or pooled_var <= 0:
        return np.nan
    return (group_a.mean() - group_b.mean()) / np.sqrt(pooled_var)


def assign_quantile_labels(series: pd.Series, q: int) -> pd.Series:
    """Create Q1, Q2, ... labels while handling duplicated cut points safely."""
    labeled = pd.Series(index=series.index, dtype="object")
    valid = series.dropna()
    if valid.empty:
        return labeled
    buckets = pd.qcut(valid, q=q, duplicates="drop")
    codes = buckets.cat.codes + 1
    labeled.loc[valid.index] = [f"Q{code}" for code in codes]
    return labeled


def design_matrix_diagnostics(exog: np.ndarray) -> tuple[int, int, float]:
    """Return simple diagnostics for rank deficiency and ill conditioning."""
    n_regressors = int(exog.shape[1])
    rank = int(np.linalg.matrix_rank(exog))
    try:
        condition_number = float(np.linalg.cond(exog))
    except np.linalg.LinAlgError:
        condition_number = np.inf
    return rank, n_regressors, condition_number


def build_treatments(df: pd.DataFrame) -> pd.DataFrame:
    """Construct shock indicators and mutually exclusive estimation groups."""
    for treat_var, _, _, _, shock_idx in TREAT_SPECS:
        df[treat_var] = (
            (df[f"h3117_{shock_idx}_mc"] == 1) & (df[f"h3117_exinteger{shock_idx}"] > 2017)
        ).astype(int)

    df["treat_windfall"] = (
        (df["h3117_5_mc"] == 1) & (df["h3117_exinteger5"] > 2017)
    ).astype(int)

    negative_treat_cols = [spec[0] for spec in TREAT_SPECS]
    df["n_negative_shocks"] = df[negative_treat_cols].sum(axis=1)
    df["treat_any_neg"] = (df["n_negative_shocks"] > 0).astype(int)
    df["strict_no_event"] = (
        (df["n_negative_shocks"] == 0) & (df["treat_windfall"] == 0)
    ).astype(int)
    df["windfall_only"] = (
        (df["treat_windfall"] == 1) & (df["n_negative_shocks"] == 0)
    ).astype(int)

    for treat_var, pure_col, _, _, _ in TREAT_SPECS:
        df[pure_col] = (
            (df[treat_var] == 1)
            & (df["n_negative_shocks"] == 1)
            & (df["treat_windfall"] == 0)
        ).astype(int)

    return df


def add_log_controls(df: pd.DataFrame) -> pd.DataFrame:
    """Create log(x + 1) controls for financial variables."""
    for col in FIN17:
        df[f"log_{col}"] = np.log1p(df[col].clip(lower=0))
    for col in FIN15:
        df[f"log_{col}"] = np.log1p(df[col].clip(lower=0))
    df["log_total_debt_15"] = np.log1p(df["total_debt_15"].fillna(0).clip(lower=0))
    return df


def build_estimation_sample(
    df: pd.DataFrame,
    y_var: str,
    treat_col: str,
    x_list: list[str],
    extra_mask: pd.Series | None = None,
) -> pd.DataFrame:
    """Return the treated-vs-control estimation sample for one shock and one outcome."""
    base_mask = (df[treat_col] == 1) | (df["strict_no_event"] == 1)
    if extra_mask is not None:
        base_mask = base_mask & extra_mask
    sub = df.loc[base_mask, [y_var, treat_col] + x_list].dropna().copy()
    sub = sub[sub[y_var].isin([1, 2, 3, 4, 5])].copy()
    return sub


def run_ols_model(
    sub: pd.DataFrame,
    y_var: str,
    treat_col: str,
    x_list: list[str],
    treat_name: str,
) -> dict[str, object] | None:
    """Estimate the OLS specification with HC3 robust standard errors."""
    if sub[treat_col].sum() < 5:
        return None
    result = smf.ols(make_formula(y_var, treat_col, x_list), data=sub).fit(cov_type="HC3")
    coef = result.params[treat_col]
    p_value = result.pvalues[treat_col]
    return {
        "treat_var": treat_name,
        "treated_group": "single_negative_shock_only",
        "control_group": "strict_no_post2017_event",
        "y_var": y_var,
        "coef": round(float(coef), 4),
        "se": round(float(result.bse[treat_col]), 4),
        "ci_lo": round(float(result.conf_int().loc[treat_col, 0]), 4),
        "ci_hi": round(float(result.conf_int().loc[treat_col, 1]), 4),
        "pval": round(float(p_value), 4),
        "sig": significance_stars(float(p_value)),
        "n_obs": int(result.nobs),
        "n_treat": int(sub[treat_col].sum()),
    }


def run_ordered_logit_model(
    sub: pd.DataFrame,
    y_var: str,
    treat_col: str,
    x_list: list[str],
    treat_name: str,
) -> dict[str, object] | None:
    """Estimate an ordered logit model as an ordinal-outcome robustness check."""
    if sub[treat_col].sum() < 5:
        return None

    exog = pd.get_dummies(sub[[treat_col] + x_list], columns=["region"], drop_first=True, dtype=float)
    exog = exog.loc[:, exog.nunique(dropna=False) > 1].copy()
    if treat_col not in exog.columns:
        return None

    model = OrderedModel(sub[y_var].astype(int), exog, distr="logit")
    result = model.fit(method="bfgs", disp=False)
    coef = float(result.params[treat_col])
    p_value = float(result.pvalues[treat_col])
    return {
        "treat_var": treat_name,
        "treated_group": "single_negative_shock_only",
        "control_group": "strict_no_post2017_event",
        "y_var": y_var,
        "coef_logodds": round(coef, 4),
        "odds_ratio": round(float(np.exp(coef)), 4),
        "se": round(float(result.bse[treat_col]), 4),
        "pval": round(p_value, 4),
        "sig": significance_stars(p_value),
        "converged": bool(result.mle_retvals.get("converged", False)),
        "n_obs": int(sub.shape[0]),
        "n_treat": int(sub[treat_col].sum()),
    }


def run_heterogeneity_ols(
    df: pd.DataFrame,
    y_var: str,
    treat_col: str,
    treat_name: str,
    x_list: list[str],
    group_name: str,
    group_val: str,
    subgroup_mask: pd.Series,
) -> dict[str, object] | None:
    """Estimate subgroup-specific OLS effects for the heterogeneity section."""
    sub = build_estimation_sample(df, y_var, treat_col, x_list, extra_mask=subgroup_mask)
    n_treat = int(sub[treat_col].sum())
    n_obs = int(sub.shape[0])
    if n_treat < HET_MIN_TREATED or n_obs < HET_MIN_OBS:
        return None
    result = smf.ols(make_formula(y_var, treat_col, x_list), data=sub).fit(cov_type="HC3")
    p_value = float(result.pvalues[treat_col])
    design_rank, n_regressors, condition_number = design_matrix_diagnostics(np.asarray(result.model.exog))
    warning_parts: list[str] = []
    if design_rank < n_regressors:
        warning_parts.append("rank_deficient_design")
    if not np.isfinite(condition_number):
        warning_parts.append("nonfinite_condition_number")
    elif condition_number > HET_CONDITION_WARN:
        warning_parts.append("high_condition_number")
    return {
        "treat_var": treat_name,
        "y_var": y_var,
        "group": group_name,
        "group_val": group_val,
        "coef": round(float(result.params[treat_col]), 4),
        "se": round(float(result.bse[treat_col]), 4),
        "ci_lo": round(float(result.conf_int().loc[treat_col, 0]), 4),
        "ci_hi": round(float(result.conf_int().loc[treat_col, 1]), 4),
        "pval": round(p_value, 4),
        "sig": significance_stars(p_value),
        "n_obs": int(result.nobs),
        "n_treat": n_treat,
        "design_rank": design_rank,
        "n_regressors": n_regressors,
        "condition_number": round(condition_number, 2) if np.isfinite(condition_number) else np.inf,
        "warning": ";".join(warning_parts),
    }


def print_separator(title: str) -> None:
    """Print a section separator to the console."""
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


# -----------------------------------------------------------------------------
# Load data and build variables
# -----------------------------------------------------------------------------
df = pd.read_csv(DATA_PATH)
df = build_treatments(df)
df = add_log_controls(df)

print(f"Tracking sample loaded: {df.shape[0]:,} rows x {df.shape[1]} columns")

print_separator("1. Outcome code validation")
for y_var in Y_VARS:
    valid_count = int(df[y_var].dropna().isin([1, 2, 3, 4, 5]).sum())
    non_missing = int(df[y_var].notna().sum())
    print(f"  {y_var}: {valid_count:,} valid coded values out of {non_missing:,} non-missing")

print_separator("2. Shock counts and estimation groups")
for treat_var, pure_col, label, _, _ in TREAT_SPECS:
    inclusive_n = int(df[treat_var].sum())
    pure_n = int(df[pure_col].sum())
    print(f"  {label:<24} inclusive={inclusive_n:>4} | single-shock only={pure_n:>4}")
print(f"  Strict no-event control: {int(df['strict_no_event'].sum()):,}")
print(f"  Windfall-only reference: {int(df['windfall_only'].sum()):,}")
print(f"  Multi-negative-shock households excluded from shock-specific models: {int((df['n_negative_shocks'] > 1).sum()):,}")


# -----------------------------------------------------------------------------
# 3. Balance check
# -----------------------------------------------------------------------------
print_separator("3. Balance check: any negative shock vs strict no-event control")

balance_vars = [
    "log_total_income_17",
    "log_total_asset_17",
    "log_total_debt_17",
    "log_total_consump_17",
    "rural_17",
    "age_17",
    "edu_17",
    "h3104",
]

bal_df = df[(df["strict_no_event"] == 1) | (df["treat_any_neg"] == 1)].copy()
bal_rows: list[dict[str, object]] = []
for var in balance_vars:
    sub = bal_df.loc[:, ["treat_any_neg", "strict_no_event", var]].dropna()
    treated = sub.loc[sub["treat_any_neg"] == 1, var]
    control = sub.loc[sub["strict_no_event"] == 1, var]
    t_stat, p_value = stats.ttest_ind(treated, control, equal_var=False)
    bal_rows.append(
        {
            "variable": var,
            "treated_group": "any_negative_shock",
            "control_group": "strict_no_post2017_event",
            "mean_treated": round(float(treated.mean()), 4),
            "mean_control": round(float(control.mean()), 4),
            "diff": round(float(treated.mean() - control.mean()), 4),
            "t_stat": round(float(t_stat), 3),
            "p_value": round(float(p_value), 4),
            "smd": round(float(pooled_standardized_mean_diff(treated, control)), 4),
            "n_treated": int(treated.shape[0]),
            "n_control": int(control.shape[0]),
        }
    )

balance_table = pd.DataFrame(bal_rows)
balance_table.to_csv(OUT_DIR / "table_2d1_balance_check.csv", index=False)
print(balance_table.to_string(index=False))
print("  Saved: table_2d1_balance_check.csv")


# -----------------------------------------------------------------------------
# 4. Main OLS effects
# -----------------------------------------------------------------------------
print_separator("4. Main effects: OLS with HC3 robust standard errors")

ols_rows: list[dict[str, object]] = []
for treat_var, pure_col, label, _, _ in TREAT_SPECS:
    for y_var in Y_VARS:
        sub = build_estimation_sample(df, y_var, pure_col, X_PRE_17)
        row = run_ols_model(sub, y_var, pure_col, X_PRE_17, treat_var)
        if row is None:
            print(f"  Skipped {label} x {y_var}: too few treated observations")
            continue
        ols_rows.append(row)
        print(
            f"  {label:<24} x {y_var}: "
            f"coef={row['coef']:+.4f}  se={row['se']:.4f}  p={row['pval']:.4f}  "
            f"N={row['n_obs']}  treated={row['n_treat']}"
        )

ols_table = pd.DataFrame(ols_rows)
ols_table.to_csv(OUT_DIR / "table_2d2_main_effects_ols.csv", index=False)
print("  Saved: table_2d2_main_effects_ols.csv")


# -----------------------------------------------------------------------------
# 5. Heterogeneity
# -----------------------------------------------------------------------------
print_separator("5. Heterogeneity: perceived income change (h5104)")
print(
    f"  Screening rule: keep only subgroups with at least {HET_MIN_OBS} observations "
    f"and {HET_MIN_TREATED} treated households."
)

df["income_q5"] = assign_quantile_labels(df["log_total_income_17"], 5)
df["asset_q4"] = assign_quantile_labels(df["log_total_asset_17"], 4)

het_rows: list[dict[str, object]] = []
y_het = "h5104"
for treat_var, pure_col, label, _, _ in TREAT_SPECS:
    if treat_var not in ["treat_illness", "treat_econ"]:
        continue

    for rural_value, rural_label in [(0, "Urban"), (1, "Rural")]:
        row = run_heterogeneity_ols(
            df=df,
            y_var=y_het,
            treat_col=pure_col,
            treat_name=treat_var,
            x_list=[col for col in X_PRE_17 if col != "rural_17"],
            group_name="urban_rural",
            group_val=rural_label,
            subgroup_mask=(df["rural_17"] == rural_value),
        )
        if row is not None:
            het_rows.append(row)

    for quintile in sorted(df["income_q5"].dropna().unique()):
        row = run_heterogeneity_ols(
            df=df,
            y_var=y_het,
            treat_col=pure_col,
            treat_name=treat_var,
            x_list=[col for col in X_PRE_17 if col != "log_total_income_17"],
            group_name="income_quintile",
            group_val=str(quintile),
            subgroup_mask=(df["income_q5"] == quintile),
        )
        if row is not None:
            het_rows.append(row)

    for quartile in sorted(df["asset_q4"].dropna().unique()):
        row = run_heterogeneity_ols(
            df=df,
            y_var=y_het,
            treat_col=pure_col,
            treat_name=treat_var,
            x_list=[col for col in X_PRE_17 if col != "log_total_asset_17"],
            group_name="asset_quartile",
            group_val=str(quartile),
            subgroup_mask=(df["asset_q4"] == quartile),
        )
        if row is not None:
            het_rows.append(row)

    for risk_value in sorted(df["h3104"].dropna().unique()):
        row = run_heterogeneity_ols(
            df=df,
            y_var=y_het,
            treat_col=pure_col,
            treat_name=treat_var,
            x_list=[col for col in X_PRE_17 if col != "h3104"],
            group_name="risk_preference",
            group_val=f"rp{int(risk_value)}",
            subgroup_mask=(df["h3104"] == risk_value),
        )
        if row is not None:
            het_rows.append(row)

het_table = pd.DataFrame(het_rows)
het_table.to_csv(OUT_DIR / "table_2d3_heterogeneity.csv", index=False)
if not het_table.empty:
    display_cols = ["treat_var", "group", "group_val", "coef", "se", "pval", "sig", "n_obs", "n_treat"]
    if (het_table["warning"] != "").any():
        display_cols += ["condition_number", "warning"]
    print(het_table[display_cols].to_string(index=False))
print("  Saved: table_2d3_heterogeneity.csv")


# -----------------------------------------------------------------------------
# 6. Robustness with 2015 controls
# -----------------------------------------------------------------------------
print_separator("6. Robustness: add 2015 baseline controls")

robust_rows: list[dict[str, object]] = []
for treat_var, pure_col, label, _, _ in TREAT_SPECS:
    for y_var in Y_VARS:
        sub = build_estimation_sample(df, y_var, pure_col, X_PRE_EXT)
        row = run_ols_model(sub, y_var, pure_col, X_PRE_EXT, treat_var)
        if row is None:
            continue
        robust_rows.append(
            {
                "treat_var": row["treat_var"],
                "y_var": row["y_var"],
                "coef_ext": row["coef"],
                "se_ext": row["se"],
                "pval_ext": row["pval"],
                "sig_ext": row["sig"],
                "n_obs": row["n_obs"],
                "n_treat": row["n_treat"],
            }
        )
        print(
            f"  {label:<24} x {y_var}: "
            f"coef={row['coef']:+.4f}  se={row['se']:.4f}  p={row['pval']:.4f}  "
            f"N={row['n_obs']}  treated={row['n_treat']}"
        )

robust_table = pd.DataFrame(robust_rows)
if not ols_table.empty and not robust_table.empty:
    robust_table = ols_table[["treat_var", "y_var", "coef", "pval"]].merge(
        robust_table[["treat_var", "y_var", "coef_ext", "pval_ext", "n_obs", "n_treat"]],
        on=["treat_var", "y_var"],
        how="left",
    )
    robust_table["coef_change_pct"] = (
        (robust_table["coef_ext"] - robust_table["coef"]) / robust_table["coef"].abs()
    ).replace([np.inf, -np.inf], np.nan).round(1)

robust_table.to_csv(OUT_DIR / "table_2d4_robustness_2015ctrl.csv", index=False)
print("  Saved: table_2d4_robustness_2015ctrl.csv")


# -----------------------------------------------------------------------------
# 7. Ordered-logit robustness
# -----------------------------------------------------------------------------
print_separator("7. Ordered-logit robustness check")

ologit_rows: list[dict[str, object]] = []
for treat_var, pure_col, label, _, _ in TREAT_SPECS:
    for y_var in Y_VARS:
        sub = build_estimation_sample(df, y_var, pure_col, X_PRE_17)
        row = run_ordered_logit_model(sub, y_var, pure_col, X_PRE_17, treat_var)
        if row is None:
            print(f"  Skipped ordered logit for {label} x {y_var}")
            continue
        ologit_rows.append(row)
        print(
            f"  {label:<24} x {y_var}: "
            f"log-odds={row['coef_logodds']:+.4f}  OR={row['odds_ratio']:.4f}  "
            f"p={row['pval']:.4f}  converged={row['converged']}"
        )

ologit_table = pd.DataFrame(ologit_rows)
ologit_table.to_csv(OUT_DIR / "table_2d5_ordered_logit.csv", index=False)
print("  Saved: table_2d5_ordered_logit.csv")


# -----------------------------------------------------------------------------
# 8. Consumption structure by mutually exclusive shock type
# -----------------------------------------------------------------------------
print_separator("8. Consumption structure by shock type")

df["other_con_raw"] = df["total_consump_19"] - df[CONSUMPTION_COMPONENTS].sum(axis=1)
df["other_con"] = df["other_con_raw"].clip(lower=0)
negative_other_count = int((df["other_con_raw"] < 0).sum())
negative_other_share = (negative_other_count / max(int(df["total_consump_19"].notna().sum()), 1)) * 100
print(
    "  Raw other_con diagnostic before clipping: "
    f"{negative_other_count} households ({negative_other_share:.2f}%) had negative residual consumption."
)
consumption_groups = [
    ("strict_no_event", "No post-2017 event"),
    ("pure_disaster", "Natural disaster only"),
    ("pure_manmade", "Man-made shock only"),
    ("pure_illness", "Serious illness only"),
    ("pure_econ", "Economic deterioration only"),
]

consumption_rows: list[dict[str, object]] = []
consumption_plot_rows: list[dict[str, object]] = []
consumption_diag_rows: list[dict[str, object]] = []
all_component_cols = CONSUMPTION_COMPONENTS + ["other_con"]

for group_col, group_label in consumption_groups:
    sub = df[(df[group_col] == 1) & (df["total_consump_19"] > 0)].copy()
    if sub.empty:
        continue

    mean_components = sub[all_component_cols].mean()
    accounted_total = float(mean_components.sum())
    mean_total_consumption = float(sub["total_consump_19"].mean())
    shares = (mean_components / accounted_total) * 100 if accounted_total > 0 else mean_components * np.nan

    row = {
        "group": group_col,
        "group_label": group_label,
        "n_households": int(sub.shape[0]),
        "mean_total_consump_19": round(mean_total_consumption, 2),
        "mean_accounted_consump": round(accounted_total, 2),
    }
    for comp_col, comp_label in zip(all_component_cols, CONSUMPTION_LABELS):
        row[f"mean_{comp_col}"] = round(float(mean_components[comp_col]), 2)
        row[f"share_{comp_label.lower()}_pct"] = round(float(shares[comp_col]), 2)
    consumption_rows.append(row)
    consumption_diag_rows.append(
        {
            "group": group_col,
            "group_label": group_label,
            "n_households": int(sub.shape[0]),
            "negative_other_raw_n": int((sub["other_con_raw"] < 0).sum()),
            "negative_other_raw_pct": round(float((sub["other_con_raw"] < 0).mean() * 100), 2),
            "min_other_raw": round(float(sub["other_con_raw"].min()), 2),
            "mean_other_raw": round(float(sub["other_con_raw"].mean()), 2),
            "mean_other_clipped": round(float(sub["other_con"].mean()), 2),
        }
    )
    consumption_plot_rows.append(
        {
            "group": group_col,
            "group_label": group_label,
            "n_households": int(sub.shape[0]),
            **{comp_col: float(shares[comp_col]) for comp_col in all_component_cols},
        }
    )

consumption_table = pd.DataFrame(consumption_rows)
consumption_table.to_csv(OUT_DIR / "table_2d6_consumption_structure.csv", index=False)
print(consumption_table[["group_label", "n_households"] + [f"share_{label.lower()}_pct" for label in CONSUMPTION_LABELS]].to_string(index=False))
print("  Saved: table_2d6_consumption_structure.csv")

consumption_diag_table = pd.DataFrame(consumption_diag_rows)
consumption_diag_table.to_csv(OUT_DIR / "table_2d6_consumption_diagnostics.csv", index=False)
print(consumption_diag_table.to_string(index=False))
print("  Saved: table_2d6_consumption_diagnostics.csv")


# -----------------------------------------------------------------------------
# 9. Figures
# -----------------------------------------------------------------------------
print_separator("9. Figures")

treat_colors = {treat_var: color for treat_var, _, _, color, _ in TREAT_SPECS}
treat_labels = {treat_var: label for treat_var, _, label, _, _ in TREAT_SPECS}

# Figure 2D-1: main effects
if not ols_table.empty:
    fig, axes = plt.subplots(3, 4, figsize=(15, 10))
    fig.suptitle(
        "Figure 2D-1: Shock Effects on Subjective Outcomes\n"
        "Single-shock treated households only; strict no-event control; OLS with HC3 standard errors",
        fontsize=12,
        fontweight="bold",
        y=1.02,
    )

    for row_idx, y_var in enumerate(Y_VARS):
        for col_idx, (treat_var, _, label, color, _) in enumerate(TREAT_SPECS):
            ax = axes[row_idx][col_idx]
            sub = ols_table[(ols_table["y_var"] == y_var) & (ols_table["treat_var"] == treat_var)]
            if sub.empty:
                ax.set_visible(False)
                continue
            r = sub.iloc[0]
            ax.barh(0, r["coef"], color=color, alpha=0.85, height=0.55)
            ax.errorbar(
                r["coef"],
                0,
                xerr=[[r["coef"] - r["ci_lo"]], [r["ci_hi"] - r["coef"]]],
                fmt="none",
                color="black",
                capsize=5,
                linewidth=1.3,
            )
            ax.axvline(0, color="black", linewidth=0.8, linestyle="--")
            ax.set_title(f"{label}\nβ = {r['coef']:.3f}{r['sig']}", fontsize=9)
            ax.set_yticks([])
            ax.set_xlabel("Coefficient", fontsize=8)
            ax.tick_params(axis="x", labelsize=8)
            if col_idx == 0:
                ax.set_ylabel(Y_LABELS[y_var], fontsize=8)

    plt.tight_layout()
    plt.savefig(OUT_DIR / "fig_2d1_main_effects.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    print("  Saved: fig_2d1_main_effects.png")

# Heterogeneity in perceived income change
if not het_table.empty:
    available_het_panels = []
    for treat_var in ["treat_illness", "treat_econ"]:
        sub = het_table[
            (het_table["treat_var"] == treat_var)
            & (het_table["group"] == "income_quintile")
            & (het_table["y_var"] == "h5104")
        ].sort_values("group_val")
        if not sub.empty:
            available_het_panels.append((treat_var, sub))

    if available_het_panels:
        n_panels = len(available_het_panels)
        fig, axes = plt.subplots(1, n_panels, figsize=(7 * n_panels, 7))
        axes = np.atleast_1d(axes)
    else:
        fig, axes = plt.subplots(1, 1, figsize=(7, 7))
        axes = np.atleast_1d(axes)

    fig.suptitle(
        "Heterogeneity in Perceived Income Change (h5104)\n"
        "Single-shock treated households only; strict no-event control",
        fontsize=12,
        fontweight="bold",
        y=0.98,
    )

    for ax, (treat_var, sub) in zip(axes, available_het_panels):
        y_pos = np.arange(sub.shape[0])
        colors = ["#C0392B" if p < 0.10 else "#7F8C8D" for p in sub["pval"]]
        ax.barh(y_pos, sub["coef"].values, color=colors, alpha=0.85, height=0.6)
        ax.errorbar(
            sub["coef"].values,
            y_pos,
            xerr=[
                sub["coef"].values - sub["ci_lo"].values,
                sub["ci_hi"].values - sub["coef"].values,
            ],
            fmt="none",
            color="black",
            capsize=4,
            linewidth=1.2,
        )
        ax.axvline(0, color="black", linewidth=0.8, linestyle="--")
        ax.set_yticks(y_pos)
        ax.set_yticklabels(sub["group_val"].values, fontsize=10)
        ax.set_xlabel("OLS coefficient (HC3)")
        ax.set_title(treat_labels[treat_var], fontweight="bold")

        sig_patch = mpatches.Patch(color="#C0392B", label="p < 0.10")
        ns_patch = mpatches.Patch(color="#7F8C8D", label="p ≥ 0.10")
        ax.legend(handles=[sig_patch, ns_patch], fontsize=9)

    for ax in axes[len(available_het_panels):]:
        ax.set_visible(False)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(OUT_DIR / "fig_2d2_heterogeneity_income.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    print("  Saved: fig_2d2_heterogeneity_income.png")

# Figure 2D-3: windfall-only descriptive comparison
windfall_only_n = int(df["windfall_only"].sum())
if windfall_only_n >= 5:
    fig, axes = plt.subplots(1, 3, figsize=(12, 5))
    fig.suptitle(
        "Figure 2D-3: Windfall-only Households vs Strict No-event Households\n"
        f"Descriptive comparison only; windfall-only N = {windfall_only_n}",
        fontsize=12,
        fontweight="bold",
    )

    windfall_sub = df[df["windfall_only"] == 1]
    control_sub = df[df["strict_no_event"] == 1]

    for ax_idx, y_var in enumerate(Y_VARS):
        ax = axes[ax_idx]
        windfall_dist = windfall_sub[y_var].dropna().value_counts(normalize=True).sort_index()
        control_dist = control_sub[y_var].dropna().value_counts(normalize=True).sort_index()
        x = np.array([1, 2, 3, 4, 5])
        windfall_vals = np.array([windfall_dist.get(i, 0.0) for i in x])
        control_vals = np.array([control_dist.get(i, 0.0) for i in x])
        width = 0.35

        ax.bar(x - width / 2, control_vals, width, label="Strict no-event", color="#7F8C8D", alpha=0.85)
        ax.bar(x + width / 2, windfall_vals, width, label="Windfall only", color="#27AE60", alpha=0.85)
        ax.set_xlabel("Outcome code")
        ax.set_ylabel("Share")
        ax.set_title(Y_LABELS[y_var], fontsize=9)
        ax.set_xticks(x)
        ax.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(OUT_DIR / "fig_2d3_windfall_descriptive.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    print("  Saved: fig_2d3_windfall_descriptive.png")

# Figure 2D-4: consumption structure by shock type
if not consumption_table.empty:
    fig, ax = plt.subplots(figsize=(11, 6))
    plot_df = pd.DataFrame(consumption_plot_rows)
    bottom = np.zeros(plot_df.shape[0])
    component_palette = plt.cm.tab10.colors[:6]

    xticklabels = [
        f"{label}\nN={n:,}"
        for label, n in zip(plot_df["group_label"], plot_df["n_households"])
    ]

    for idx, (comp_col, comp_label) in enumerate(zip(all_component_cols, CONSUMPTION_LABELS)):
        values = plot_df[comp_col].values
        bars = ax.bar(
            np.arange(plot_df.shape[0]),
            values,
            bottom=bottom,
            color=component_palette[idx],
            label=comp_label,
            edgecolor="white",
            linewidth=0.5,
        )
        for bar, value, prior in zip(bars, values, bottom):
            if value >= 5:
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    prior + value / 2,
                    f"{value:.1f}%",
                    ha="center",
                    va="center",
                    fontsize=7.5,
                    color="white",
                    fontweight="bold",
                )
        bottom += values

    ax.set_xticks(np.arange(plot_df.shape[0]))
    ax.set_xticklabels(xticklabels)
    ax.set_ylabel("Share of total consumption (%)")
    ax.set_xlabel("Mutually exclusive household group")
    ax.set_ylim(0, 105)
    ax.set_title(
        "Figure 2D-4: Consumption Structure by Shock Type (2019)\n"
        "Single-shock groups only; strict no-event households used as the baseline group"
    )
    ax.legend(loc="upper right", bbox_to_anchor=(1.19, 1.0))
    plt.tight_layout()
    plt.savefig(OUT_DIR / "fig_2d4_consumption_structure_by_shock.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    print("  Saved: fig_2d4_consumption_structure_by_shock.png")


# -----------------------------------------------------------------------------
# 10. Summary table
# -----------------------------------------------------------------------------
print_separator("10. Summary table")

if not ols_table.empty:
    summary_table = ols_table.pivot_table(
        index="treat_var",
        columns="y_var",
        values=["coef", "se", "pval", "sig", "n_obs", "n_treat"],
        aggfunc="first",
    )
    summary_table.columns = ["_".join(col) for col in summary_table.columns]
    summary_table = summary_table.reset_index()
    summary_table.to_csv(OUT_DIR / "table_2d_summary.csv", index=False)
    print("  Saved: table_2d_summary.csv")


# -----------------------------------------------------------------------------
# 11. Console summary
# -----------------------------------------------------------------------------
print_separator("11. Key findings")

if not ols_table.empty:
    print("\nMain OLS estimates:")
    for _, row in ols_table.iterrows():
        print(
            f"  {treat_labels[row['treat_var']]:<24} -> {row['y_var']}: "
            f"β={row['coef']:+.4f} {row['sig'] or '(n.s.)'} | "
            f"N={row['n_obs']} | treated={row['n_treat']}"
        )

if not ologit_table.empty:
    merged_signs = ols_table.merge(
        ologit_table[["treat_var", "y_var", "coef_logodds", "pval"]],
        on=["treat_var", "y_var"],
        how="left",
        suffixes=("_ols", "_ologit"),
    )
    print("\nOLS vs ordered-logit sign consistency:")
    for _, row in merged_signs.iterrows():
        sign_consistent = np.sign(row["coef"]) == np.sign(row["coef_logodds"]) if pd.notna(row["coef_logodds"]) else False
        print(
            f"  {treat_labels[row['treat_var']]:<24} -> {row['y_var']}: "
            f"OLS={row['coef']:+.4f}, Ordered Logit={row['coef_logodds']:+.4f} | "
            f"{'consistent' if sign_consistent else 'check'}"
        )

print(
    "\nInterpretation note for h5105:\n"
    "  Lower h5105 codes indicate higher reported consumption. A negative shock that lowers h5105\n"
    "  should be interpreted as higher realized consumption, which can reflect forced spending\n"
    "  such as medical expenses. It should not be described as a welfare improvement."
)

print_separator("Step 2D complete: output files")
for path in sorted(OUT_DIR.glob("*")):
    print(f"  {path.name} ({path.stat().st_size / 1024:.1f} KB)")
