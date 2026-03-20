from __future__ import annotations

import json
import math
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import spearmanr
from scipy.stats.mstats import winsorize
from sklearn.metrics import cohen_kappa_score
from statsmodels.miscmodels.ordinal_model import OrderedModel
from textwrap import dedent


ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "report"
OUT_DIR = REPORT_DIR / "outputs"
SOURCE_DIR = OUT_DIR / "source"

DATA_FULL = ROOT / "Data-panel" / "master_panel.csv"
DATA_TRACK = ROOT / "Data-panel" / "master_panel_tracking.csv"


plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "xtick.labelsize": 8,
        "ytick.labelsize": 9,
        "legend.fontsize": 8,
        "figure.titlesize": 13,
    }
)


LIKERT_LABELS = {
    "h5103": {
        1: "Large\nsurplus",
        2: "Slight\nsurplus",
        3: "Balanced",
        4: "Slight\ndeficit",
        5: "Large\ndeficit",
    },
    "h5104": {
        1: "Increased\nsubstantially",
        2: "Increased\nslightly",
        3: "About\nthe same",
        4: "Decreased\nslightly",
        5: "Decreased\nsubstantially",
    },
    "h5105": {
        1: "Increased\nsubstantially",
        2: "Increased\nslightly",
        3: "About\nthe same",
        4: "Decreased\nslightly",
        5: "Decreased\nsubstantially",
    },
}

VAR_TITLES = {
    "h5103": "Income-Expense Balance (2019)",
    "h5104": "Perceived Income Change vs 2016",
    "h5105": "Perceived Consumption Change vs 2016",
}

CAT_ORDER = ["food", "resident", "travel", "educ", "medical", "other"]
CAT_LABELS = {
    "food": "Food",
    "resident": "Housing",
    "travel": "Transport",
    "educ": "Education",
    "medical": "Healthcare",
    "other": "Other",
}
CAT_COLORS = {
    "food": "#4C72B0",
    "resident": "#55A868",
    "travel": "#C44E52",
    "educ": "#8172B3",
    "medical": "#CCB974",
    "other": "#8C8C8C",
}

SECTION3_QS = ["Q1", "Q3", "Q5"]
SECTION3_Q_LABELS = {"Q1": "Q1", "Q3": "Q3", "Q5": "Q5"}

SECTION4_SHOCK_LABELS = {
    "disaster": "Natural disaster",
    "manmade": "Man-made shock",
    "illness": "Serious illness",
    "econ": "Economic deterioration",
}

MATRIX_COLORS = {
    "match": "#D8F0D2",
    "mismatch": "#F5D0D0",
    "na": "#E8E8E8",
}


def ensure_dirs() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    SOURCE_DIR.mkdir(parents=True, exist_ok=True)


def copy_source_assets() -> None:
    source_files = [
        ROOT / "outputs" / "2B" / "table_2b4_baseline_comparison.csv",
        ROOT / "outputs" / "2B" / "table_2b2_ordered_logit.csv",
        ROOT / "outputs" / "2B" / "fig_2b3_feature_importance.png",
        ROOT / "outputs" / "2B" / "LLM" / "b3a_t1_predictions.csv",
        ROOT / "outputs" / "2B" / "LLM" / "b3a_t2_consumption.csv",
        ROOT / "outputs" / "2B" / "LLM" / "table_b3a_t1_eval.csv",
        ROOT / "outputs" / "2B" / "LLM" / "table_b3a_t2_engel.csv",
        ROOT / "outputs" / "2B" / "LLM" / "table_b3a_t2_eval.csv",
        ROOT / "outputs" / "2B" / "LLM" / "table_b3a_t3_eval.csv",
        ROOT / "outputs" / "2B" / "LLM" / "table_b3a_sampling.csv",
        ROOT / "outputs" / "2D" / "table_2d1_balance_check.csv",
        ROOT / "outputs" / "2D" / "table_2d2_main_effects_ols.csv",
        ROOT / "outputs" / "2D" / "table_2d3_heterogeneity.csv",
        ROOT / "outputs" / "2D" / "table_2d6_consumption_structure.csv",
        ROOT / "outputs" / "2D" / "fig_2d1_main_effects.png",
        ROOT / "outputs" / "2D" / "fig_2d2_heterogeneity_income.png",
        ROOT / "outputs" / "2D" / "LLM" / "b3a_2d_predictions.csv",
        ROOT / "outputs" / "2D" / "LLM" / "b3a_2d_sample.csv",
    ]
    for src in source_files:
        shutil.copy2(src, SOURCE_DIR / src.name)

    shutil.copy2(
        ROOT / "outputs" / "2B" / "fig_2b3_feature_importance.png",
        OUT_DIR / "fig_section3_xgboost_feature_importance.png",
    )
    shutil.copy2(
        ROOT / "outputs" / "2D" / "fig_2d1_main_effects.png",
        OUT_DIR / "fig_section4_main_effects.png",
    )
    shutil.copy2(
        ROOT / "outputs" / "2D" / "fig_2d2_heterogeneity_income.png",
        OUT_DIR / "fig_section4_heterogeneity_income.png",
    )


def pct_string(value: float, digits: int = 1) -> str:
    return f"{value:.{digits}f}\\%"


def p_string(value: float) -> str:
    if pd.isna(value):
        return ""
    if value < 0.001:
        return "<0.001"
    return f"{value:.3f}"


def significance(pval: float) -> str:
    if pd.isna(pval):
        return ""
    if pval < 0.01:
        return "***"
    if pval < 0.05:
        return "**"
    if pval < 0.10:
        return "*"
    return ""


def table_summary_stats(df_full: pd.DataFrame, df_track: pd.DataFrame) -> dict[str, float]:
    rows = []

    def add_continuous(label: str, col: str) -> None:
        a = df_full[col].dropna()
        b = df_track[col].dropna()
        _, pval = stats.ttest_ind(a, b, equal_var=False)
        rows.append(
            {
                "label": label,
                "full": f"{a.mean():.2f} ({a.std(ddof=1):.2f})",
                "track": f"{b.mean():.2f} ({b.std(ddof=1):.2f})",
                "pval": p_string(float(pval)),
            }
        )

    def add_binary(label: str, col: str, value: int | float = 1) -> None:
        full = df_full[col].dropna()
        track = df_track[col].dropna()
        full_pct = (full.eq(value).mean() * 100.0)
        track_pct = (track.eq(value).mean() * 100.0)
        ct = pd.DataFrame(
            {
                "full": full.value_counts().sort_index(),
                "track": track.value_counts().sort_index(),
            }
        ).fillna(0.0)
        chi2, pval, _, _ = stats.chi2_contingency(ct.T)
        rows.append(
            {
                "label": label,
                "full": pct_string(full_pct),
                "track": pct_string(track_pct),
                "pval": p_string(float(pval)),
            }
        )

    rows.append({"label": "Households", "full": f"{len(df_full):,}", "track": f"{len(df_track):,}", "pval": ""})
    add_continuous("Age (years)", "age_19")
    add_binary("Male respondent", "sex_19", 1)
    add_binary("Rural household", "rural", 1)
    add_binary("East region", "region", 1)
    add_binary("Central region", "region", 2)
    add_binary("West region", "region", 3)
    add_binary("Northeast region", "region", 4)
    add_continuous("Annual household income (CNY)", "total_income_19")
    add_continuous("Total household assets (CNY)", "total_asset_19")
    add_continuous("Annual household consumption (CNY)", "total_consump_19")
    add_continuous("Total household debt (CNY)", "total_debt_19")
    add_continuous("Income-expense balance (h5103)", "h5103")
    add_continuous("Perceived income change (h5104)", "h5104")
    add_continuous("Perceived consumption change (h5105)", "h5105")
    add_continuous("Risk preference (h3104)", "h3104")

    table_lines = [
        r"\begin{table}[H]",
        r"\centering",
        r"\caption{Summary Statistics: Full 2019 Cross-Section vs. 15--17--19 Tracking Panel}",
        r"\label{tab:summary_stats_report}",
        r"\small",
        r"\begin{tabularx}{\textwidth}{lccc}",
        r"\toprule",
        r"Variable & Full sample & Tracking sample & $p$-value \\",
        r"\midrule",
    ]
    for row in rows:
        label = row["label"].replace("&", r"\&")
        table_lines.append(f"{label} & {row['full']} & {row['track']} & {row['pval']} \\\\")
    table_lines.extend(
        [
            r"\bottomrule",
            r"\end{tabularx}",
            r"\vspace{0.4em}",
            r"\begin{minipage}{0.96\textwidth}",
            r"\footnotesize Notes: Continuous variables are reported as mean (SD). Binary variables are reported as percentages. $p$-values come from Welch two-sample $t$-tests for continuous variables and $\chi^2$ tests for binary indicators. The tracking panel preserves the subjective-outcome distributions closely, but it is older, more rural, and somewhat less affluent than the full 2019 cross-section.",
            r"\end{minipage}",
            r"\end{table}",
        ]
    )
    (OUT_DIR / "table_section2_summary_stats.tex").write_text("\n".join(table_lines) + "\n", encoding="utf-8")

    return {
        "n_full": int(len(df_full)),
        "n_track": int(len(df_track)),
    }


def figure_b0_outcomes(df_full: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.6))
    colors = ["#4C72B0", "#55A868", "#C44E52", "#8172B3", "#CCB974"]

    for ax, var in zip(axes, ["h5103", "h5104", "h5105"]):
        series = df_full[var].dropna().astype(int)
        series = series[series.isin([1, 2, 3, 4, 5])]
        pct = series.value_counts(normalize=True).sort_index() * 100.0
        xs = np.arange(1, 6)
        vals = [pct.get(i, 0.0) for i in xs]
        bars = ax.bar(xs, vals, color=colors, width=0.72, edgecolor="white", linewidth=0.8)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2.0, val + 0.7, f"{val:.1f}%", ha="center", va="bottom", fontsize=8)
        ax.set_xticks(xs)
        ax.set_xticklabels([LIKERT_LABELS[var][i] for i in xs], fontsize=7.5)
        ax.set_title(VAR_TITLES[var], pad=8)
        ax.set_ylabel("Share (%)")
        ax.set_ylim(0, max(vals) * 1.18)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.set_axisbelow(True)
        ax.text(0.98, 0.98, f"N={len(series):,}", transform=ax.transAxes, ha="right", va="top", fontsize=8, color="#666666")

    fig.suptitle("B0 Ground Truth: Subjective Outcome Distributions in CHFS 2019", y=1.02, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_b0_outcome_distributions.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def figure_b0_consumption(df_full: pd.DataFrame) -> None:
    df = df_full.copy()
    df = df[(df["total_income_19"] > 0) & (df["total_consump_19"] > 0)].copy()
    df["other_con"] = np.maximum(
        df["total_consump_19"] - df[["food_con", "resident_con", "travel_con", "educ_con", "medical_con"]].sum(axis=1),
        0.0,
    )
    df["income_q5"] = pd.qcut(df["total_income_19"], 5, labels=["Q1", "Q2", "Q3", "Q4", "Q5"])
    for cat in CAT_ORDER:
        source_col = f"{cat}_con" if cat != "other" else "other_con"
        df[f"{cat}_share"] = df[source_col] / df["total_consump_19"] * 100.0

    grouped = df.groupby("income_q5", observed=True)[[f"{cat}_share" for cat in CAT_ORDER]].mean()

    fig, ax = plt.subplots(figsize=(9.2, 4.8))
    bottom = np.zeros(len(grouped))
    x = np.arange(len(grouped))
    for cat in CAT_ORDER:
        vals = grouped[f"{cat}_share"].values
        ax.bar(x, vals, bottom=bottom, color=CAT_COLORS[cat], edgecolor="white", linewidth=0.6, label=CAT_LABELS[cat])
        bottom += vals

    ax.set_xticks(x)
    ax.set_xticklabels(grouped.index.tolist())
    ax.set_ylabel("Share of annual household consumption (%)")
    ax.set_title("B0 Ground Truth: Consumption Structure by Income Quintile", pad=8)
    ax.legend(ncol=3, fontsize=8, frameon=False, bbox_to_anchor=(0.5, -0.12), loc="upper center")
    ax.set_ylim(0, 100)
    ax.grid(axis="y", linestyle="--", alpha=0.25)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_b0_consumption_quintiles.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def table_ordered_logit_selected() -> None:
    df = pd.read_csv(ROOT / "outputs" / "2B" / "table_2b2_ordered_logit.csv")
    selected = [
        ("age_19", "Age"),
        ("edu_19", "Education"),
        ("log_income", "Log income"),
        ("log_asset", "Log assets"),
        ("log_consump", "Log consumption"),
        ("has_debt", "Has debt"),
        ("h3104", "Risk preference"),
        ("h5104", "Perceived income change"),
    ]
    models = [("Model A (h5103)", "h5103"), ("Model B (h5104)", "h5104"), ("Model C (h5105)", "h5105")]
    lookup = {(row["Model"], row["Variable"]): row for _, row in df.iterrows()}

    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Selected Ordered-Logit Coefficients}",
        r"\label{tab:ordered_logit_selected}",
        r"\small",
        r"\begin{tabular}{lccc}",
        r"\toprule",
        r"Predictor & Model A: h5103 & Model B: h5104 & Model C: h5105 \\",
        r"\midrule",
    ]
    for var, label in selected:
        row_values = []
        for model, _ in models:
            item = lookup.get((model, var))
            if item is None:
                row_values.append("")
                continue
            coef = float(item["Coef"])
            pval = float(item["p"])
            row_values.append(f"{coef:.3f}{significance(pval)}")
        lines.append(f"{label} & {' & '.join(row_values)} \\\\")
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\vspace{0.4em}",
            r"\begin{minipage}{0.92\textwidth}",
            r"\footnotesize Notes: Model C includes \texttt{h5104} as an additional predictor when explaining \texttt{h5105}. $^{*}p<0.10$, $^{**}p<0.05$, $^{***}p<0.01$.",
            r"\end{minipage}",
            r"\end{table}",
        ]
    )
    (OUT_DIR / "table_section3_ordered_logit_selected.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def figure_section3_consumption() -> dict[str, float]:
    df = pd.read_csv(ROOT / "outputs" / "2B" / "LLM" / "b3a_t2_consumption.csv")
    df["income_q5"] = pd.qcut(df["total_income_19"], 5, labels=["Q1", "Q2", "Q3", "Q4", "Q5"])

    true_cols = {cat: f"{cat}_true_pct" if cat != "other" else "other_true_pct" for cat in CAT_ORDER}
    pred_cols = {cat: f"{cat}_pred" if cat != "other" else "other_pred" for cat in CAT_ORDER}

    grouped_true = df.groupby("income_q5", observed=True)[list(true_cols.values())].mean()
    grouped_pred = df.groupby("income_q5", observed=True)[list(pred_cols.values())].mean()

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.8), sharey=True)
    for ax, q in zip(axes, SECTION3_QS):
        true_vals = [grouped_true.loc[q, true_cols[cat]] for cat in CAT_ORDER]
        pred_vals = [grouped_pred.loc[q, pred_cols[cat]] for cat in CAT_ORDER]
        x = np.array([0, 1])
        width = 0.62
        true_bottom = 0.0
        pred_bottom = 0.0
        for cat in CAT_ORDER:
            tv = grouped_true.loc[q, true_cols[cat]]
            pv = grouped_pred.loc[q, pred_cols[cat]]
            ax.bar(x[0], tv, bottom=true_bottom, width=width, color=CAT_COLORS[cat], edgecolor="white", linewidth=0.6)
            ax.bar(x[1], pv, bottom=pred_bottom, width=width, color=CAT_COLORS[cat], edgecolor="white", linewidth=0.6)
            true_bottom += tv
            pred_bottom += pv
        ax.set_xticks(x)
        ax.set_xticklabels(["True", "LLM"])
        ax.set_title(f"{SECTION3_Q_LABELS[q]}")
        ax.set_ylim(0, 100)
        ax.grid(axis="y", linestyle="--", alpha=0.25)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Consumption share (%)")
    legend_handles = [
        plt.Line2D([0], [0], color=CAT_COLORS[cat], linewidth=8, label=CAT_LABELS[cat]) for cat in CAT_ORDER
    ]
    fig.legend(handles=legend_handles, ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.03), loc="upper center")
    fig.suptitle("Consumption Structure by Income Quintile: True Data vs. LLM", y=1.03, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_section3_consumption_q135.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    scatter_rows = []
    rho_map: dict[str, float] = {}
    for cat in CAT_ORDER:
        cat_true = [grouped_true.loc[q, true_cols[cat]] for q in grouped_true.index]
        cat_pred = [grouped_pred.loc[q, pred_cols[cat]] for q in grouped_pred.index]
        rho_map[cat] = float(spearmanr(cat_true, cat_pred).statistic)
        for q in grouped_true.index:
            scatter_rows.append(
                {
                    "category": cat,
                    "quintile": q,
                    "true": grouped_true.loc[q, true_cols[cat]],
                    "pred": grouped_pred.loc[q, pred_cols[cat]],
                }
            )
    scatter = pd.DataFrame(scatter_rows)
    overall_rho = float(spearmanr(scatter["true"], scatter["pred"]).statistic)

    fig, ax = plt.subplots(figsize=(6.6, 5.6))
    for cat in CAT_ORDER:
        sub = scatter[scatter["category"] == cat]
        ax.scatter(sub["true"], sub["pred"], s=60, color=CAT_COLORS[cat], alpha=0.9, label=f"{CAT_LABELS[cat]} ($\\rho$={rho_map[cat]:.2f})")
    min_val = min(scatter["true"].min(), scatter["pred"].min()) - 1.0
    max_val = max(scatter["true"].max(), scatter["pred"].max()) + 1.0
    ax.plot([min_val, max_val], [min_val, max_val], linestyle="--", color="#555555", linewidth=1)
    ax.set_xlim(min_val, max_val)
    ax.set_ylim(min_val, max_val)
    ax.set_xlabel("True subgroup mean (%)")
    ax.set_ylabel("LLM subgroup mean (%)")
    ax.set_title("Subgroup Mean Alignment Across Quintiles", pad=8)
    ax.grid(linestyle="--", alpha=0.25)
    ax.legend(frameon=False, fontsize=7, loc="upper left")
    ax.text(0.98, 0.02, f"Overall Spearman $\\rho$ = {overall_rho:.2f}", transform=ax.transAxes, ha="right", va="bottom", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_section3_rank_scatter.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    return {
        "section3_overall_rho": overall_rho,
        "section3_food_rho": rho_map["food"],
    }


def table_shock_sizes(df_track: pd.DataFrame) -> dict[str, int]:
    df = df_track.copy()
    treat_specs = [
        ("pure_disaster", 1),
        ("pure_manmade", 2),
        ("pure_illness", 3),
        ("pure_econ", 4),
    ]
    for col_name, idx in treat_specs:
        treat_col = f"treat_{idx}"
        df[treat_col] = ((df[f"h3117_{idx}_mc"] == 1) & (df[f"h3117_exinteger{idx}"] > 2017)).astype(int)
    df["treat_windfall"] = ((df["h3117_5_mc"] == 1) & (df["h3117_exinteger5"] > 2017)).astype(int)
    negative_cols = [f"treat_{idx}" for _, idx in treat_specs]
    df["n_negative_shocks"] = df[negative_cols].sum(axis=1)
    df["strict_no_event"] = ((df["n_negative_shocks"] == 0) & (df["treat_windfall"] == 0)).astype(int)
    for col_name, idx in treat_specs:
        df[col_name] = ((df[f"treat_{idx}"] == 1) & (df["n_negative_shocks"] == 1) & (df["treat_windfall"] == 0)).astype(int)

    counts = {
        "Natural disaster": int(df["pure_disaster"].sum()),
        "Man-made shock": int(df["pure_manmade"].sum()),
        "Serious illness": int(df["pure_illness"].sum()),
        "Economic deterioration": int(df["pure_econ"].sum()),
        "Strict control": int(df["strict_no_event"].sum()),
    }

    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Shock Definitions and Raw Group Sizes}",
        r"\label{tab:shock_sizes}",
        r"\small",
        r"\begin{tabular}{llr}",
        r"\toprule",
        r"Group & Definition & $N$ \\",
        r"\midrule",
        r"Natural disaster & Single negative shock only; no windfall after 2017 & " + f"{counts['Natural disaster']:,}" + r" \\",
        r"Man-made shock & Single negative shock only; no windfall after 2017 & " + f"{counts['Man-made shock']:,}" + r" \\",
        r"Serious illness & Single negative shock only; no windfall after 2017 & " + f"{counts['Serious illness']:,}" + r" \\",
        r"Economic deterioration & Single negative shock only; no windfall after 2017 & " + f"{counts['Economic deterioration']:,}" + r" \\",
        r"Strict control & No post-2017 negative shock and no windfall & " + f"{counts['Strict control']:,}" + r" \\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\vspace{0.4em}",
        r"\begin{minipage}{0.92\textwidth}",
        r"\footnotesize Notes: Counts are raw design-group sizes before outcome- and covariate-specific estimation filtering.",
        r"\end{minipage}",
        r"\end{table}",
    ]
    (OUT_DIR / "table_section4_shock_sizes.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return counts


def table_main_effects() -> dict[str, float]:
    df = pd.read_csv(ROOT / "outputs" / "2D" / "table_2d2_main_effects_ols.csv")
    order = ["treat_disaster", "treat_manmade", "treat_illness", "treat_econ"]
    label_map = {
        "treat_disaster": "Natural disaster",
        "treat_manmade": "Man-made shock",
        "treat_illness": "Serious illness",
        "treat_econ": "Economic deterioration",
    }
    wide = {}
    for treat in order:
        sub = df[df["treat_var"] == treat].set_index("y_var")
        wide[treat] = sub

    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Main OLS Effects of Post-2017 Negative Shocks}",
        r"\label{tab:main_effects_report}",
        r"\small",
        r"\begin{tabular}{lccc}",
        r"\toprule",
        r"Shock type & h5103 & h5104 & h5105 \\",
        r"\midrule",
    ]
    for treat in order:
        sub = wide[treat]
        entries = []
        for var in ["h5103", "h5104", "h5105"]:
            coef = sub.loc[var, "coef"]
            pval = sub.loc[var, "pval"]
            entries.append(f"{coef:.3f}{significance(pval)}")
        lines.append(f"{label_map[treat]} & {' & '.join(entries)} \\\\")
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\vspace{0.4em}",
            r"\begin{minipage}{0.92\textwidth}",
            r"\footnotesize Notes: OLS with HC3 robust standard errors. Positive coefficients imply worse subjective conditions for \texttt{h5103} and \texttt{h5104}; for \texttt{h5105}, lower values indicate higher reported consumption, so negative coefficients imply post-shock consumption contraction. $^{*}p<0.10$, $^{**}p<0.05$, $^{***}p<0.01$.",
            r"\end{minipage}",
            r"\end{table}",
        ]
    )
    (OUT_DIR / "table_section4_main_effects.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {
        "illness_h5105_coef": float(wide["treat_illness"].loc["h5105", "coef"]),
        "illness_h5105_p": float(wide["treat_illness"].loc["h5105", "pval"]),
    }


def figure_section4_direction_matrix(df_track: pd.DataFrame) -> dict[str, float]:
    track = df_track.copy()
    treat_specs = [("disaster", 1), ("manmade", 2), ("illness", 3), ("econ", 4)]
    for name, idx in treat_specs:
        track[f"treat_{name}"] = ((track[f"h3117_{idx}_mc"] == 1) & (track[f"h3117_exinteger{idx}"] > 2017)).astype(int)
    track["treat_windfall"] = ((track["h3117_5_mc"] == 1) & (track["h3117_exinteger5"] > 2017)).astype(int)
    neg_cols = [f"treat_{name}" for name, _ in treat_specs]
    track["n_negative_shocks"] = track[neg_cols].sum(axis=1)
    track["strict_no_event"] = ((track["n_negative_shocks"] == 0) & (track["treat_windfall"] == 0)).astype(int)
    for name, _ in treat_specs:
        track[f"pure_{name}"] = ((track[f"treat_{name}"] == 1) & (track["n_negative_shocks"] == 1) & (track["treat_windfall"] == 0)).astype(int)
    for col in ["total_income_17", "total_asset_17", "total_debt_17", "total_consump_17"]:
        track[f"log_{col}"] = np.log1p(track[col].clip(lower=0))
    valid = track["log_total_income_17"].dropna()
    track["income_q5"] = pd.Series(index=track.index, dtype="object")
    track.loc[valid.index, "income_q5"] = [f"Q{code}" for code in pd.qcut(valid, q=5, duplicates="drop").cat.codes + 1]

    x_pre_17 = [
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
    het_min_obs = 30
    het_min_treat = 10

    ols_rows = []
    for shock, _ in treat_specs:
        pure_col = f"pure_{shock}"
        for var in ["h5103", "h5104", "h5105"]:
            for group_name, groups in [
                ("urban_rural", [("Urban", track["rural_17"] == 0), ("Rural", track["rural_17"] == 1)]),
                ("income_quintile", [(q, track["income_q5"] == q) for q in ["Q1", "Q2", "Q3", "Q4", "Q5"]]),
            ]:
                for group_val, mask in groups:
                    x_list = x_pre_17.copy()
                    if group_name == "urban_rural":
                        x_list = [c for c in x_list if c != "rural_17"]
                    if group_name == "income_quintile":
                        x_list = [c for c in x_list if c != "log_total_income_17"]
                    base_mask = ((track[pure_col] == 1) | (track["strict_no_event"] == 1)) & mask
                    sub = track.loc[base_mask, [var, pure_col] + x_list].dropna().copy()
                    sub = sub[sub[var].isin([1, 2, 3, 4, 5])]
                    n_treat = int(sub[pure_col].sum()) if len(sub) else 0
                    if len(sub) < het_min_obs or n_treat < het_min_treat:
                        ols_rows.append(
                            {
                                "shock": shock,
                                "group": group_name,
                                "group_val": group_val,
                                "variable": var,
                                "status": "na",
                                "n_treat": n_treat,
                            }
                        )
                        continue
                    x_terms = [f"C({name})" if name == "region" else name for name in x_list]
                    formula = f"{var} ~ {pure_col} + " + " + ".join(x_terms)
                    res = statsmodels_fit(formula, sub)
                    coef = float(res.params[pure_col])
                    ols_rows.append(
                        {
                            "shock": shock,
                            "group": group_name,
                            "group_val": group_val,
                            "variable": var,
                            "status": "ok",
                            "sign": int(np.sign(coef)) if coef != 0 else 0,
                            "coef": coef,
                            "n_treat": n_treat,
                        }
                    )

    ols_df = pd.DataFrame(ols_rows)

    sample = pd.read_csv(ROOT / "outputs" / "2D" / "LLM" / "b3a_2d_sample.csv")
    preds = pd.read_csv(ROOT / "outputs" / "2D" / "LLM" / "b3a_2d_predictions.csv")
    llm = sample.merge(preds, on=["sample_index", "hhid", "shock_group"], how="inner")
    llm = llm.merge(track[["hhid", "income_q5"]], on="hhid", how="left")

    llm_rows = []
    ctrl = llm[llm["shock_group"] == "control"].copy()
    for shock in ["disaster", "manmade", "illness", "econ"]:
        subshock = llm[llm["shock_group"] == shock].copy()
        for var in ["h5103", "h5104", "h5105"]:
            for group_name, values in [("urban_rural", ["Urban", "Rural"]), ("income_quintile", ["Q1", "Q2", "Q3", "Q4", "Q5"])]:
                for group_val in values:
                    if group_name == "urban_rural":
                        ctrl_sub = ctrl[ctrl["rural_17"] == (0 if group_val == "Urban" else 1)]
                        shock_sub = subshock[subshock["rural_17"] == (0 if group_val == "Urban" else 1)]
                    else:
                        ctrl_sub = ctrl[ctrl["income_q5"] == group_val]
                        shock_sub = subshock[subshock["income_q5"] == group_val]
                    if len(ctrl_sub) == 0 or len(shock_sub) == 0:
                        llm_rows.append(
                            {
                                "shock": shock,
                                "group": group_name,
                                "group_val": group_val,
                                "variable": var,
                                "status": "na",
                                "ctrl_n": len(ctrl_sub),
                                "shock_n": len(shock_sub),
                            }
                        )
                        continue
                    delta = float(shock_sub[f"{var}_pred"].mean() - ctrl_sub[f"{var}_pred"].mean())
                    llm_rows.append(
                        {
                            "shock": shock,
                            "group": group_name,
                            "group_val": group_val,
                            "variable": var,
                            "status": "ok",
                            "sign": int(np.sign(delta)) if delta != 0 else 0,
                            "delta": delta,
                            "ctrl_n": len(ctrl_sub),
                            "shock_n": len(shock_sub),
                        }
                    )
    llm_df = pd.DataFrame(llm_rows)

    merged = ols_df.merge(
        llm_df,
        on=["shock", "group", "group_val", "variable"],
        how="outer",
        suffixes=("_ols", "_llm"),
    )
    merged["direction_match"] = np.where(
        (merged["status_ols"] == "ok") & (merged["status_llm"] == "ok"),
        merged["sign_ols"] == merged["sign_llm"],
        np.nan,
    )
    merged["display"] = np.where(
        merged["direction_match"].isna(),
        "N/A",
        np.where(merged["direction_match"], "check", "cross"),
    )
    merged.to_csv(OUT_DIR / "table_section4_direction_matrix.csv", index=False)

    panel_specs = [
        ("Urban/rural subgroups", "urban_rural", ["Urban", "Rural"]),
        ("Income-quintile subgroups", "income_quintile", ["Q1", "Q2", "Q3", "Q4", "Q5"]),
    ]

    fig, axes = plt.subplots(2, 1, figsize=(8.8, 10.8), gridspec_kw={"height_ratios": [1, 2.2]})
    for ax, (title, group_name, group_order) in zip(axes, panel_specs):
        block = merged[merged["group"] == group_name].copy()
        ordered_rows = []
        for shock in ["disaster", "manmade", "illness", "econ"]:
            for gval in group_order:
                ordered_rows.append((shock, gval))

        for row_idx, (shock, group_val) in enumerate(ordered_rows):
            row_label = f"{SECTION4_SHOCK_LABELS[shock]} | {group_val}"
            for col_idx, var in enumerate(["h5103", "h5104", "h5105"]):
                sub = block[(block["shock"] == shock) & (block["group_val"] == group_val) & (block["variable"] == var)]
                if sub.empty:
                    display = "N/A"
                    fill = MATRIX_COLORS["na"]
                else:
                    display = sub.iloc[0]["display"]
                    fill = MATRIX_COLORS["na"] if display == "N/A" else MATRIX_COLORS["match"] if display == "check" else MATRIX_COLORS["mismatch"]
                rect = plt.Rectangle((col_idx, row_idx), 1, 1, facecolor=fill, edgecolor="white", linewidth=1.1)
                ax.add_patch(rect)
                if display == "check":
                    ax.text(col_idx + 0.5, row_idx + 0.5, r"$\checkmark$", ha="center", va="center", fontsize=13)
                elif display == "cross":
                    ax.text(col_idx + 0.5, row_idx + 0.5, r"$\times$", ha="center", va="center", fontsize=13)
                else:
                    ax.text(col_idx + 0.5, row_idx + 0.5, "N/A", ha="center", va="center", fontsize=8.2, color="#555555")
            if row_idx < len(ordered_rows) - 1 and ordered_rows[row_idx + 1][0] != shock:
                ax.plot([0, 3], [row_idx + 1, row_idx + 1], color="#BDBDBD", linewidth=1.2)

        ax.set_xlim(0, 3)
        ax.set_ylim(len(ordered_rows), 0)
        ax.set_xticks(np.arange(3) + 0.5)
        ax.set_xticklabels(["h5103", "h5104", "h5105"])
        ax.set_yticks(np.arange(len(ordered_rows)) + 0.5)
        ax.set_yticklabels([f"{SECTION4_SHOCK_LABELS[s]} | {g}" for s, g in ordered_rows], fontsize=8)
        ax.set_title(title, pad=8)
        ax.tick_params(axis="both", length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)

    fig.suptitle("2D LLM Direction Consistency Matrix: OLS Subgroup Sign vs. LLM Subgroup Delta Sign", y=0.995, fontweight="bold")
    legend_handles = [
        plt.Line2D([0], [0], marker="s", color="w", markerfacecolor=MATRIX_COLORS["match"], markersize=10, label="Direction match"),
        plt.Line2D([0], [0], marker="s", color="w", markerfacecolor=MATRIX_COLORS["mismatch"], markersize=10, label="Direction mismatch"),
        plt.Line2D([0], [0], marker="s", color="w", markerfacecolor=MATRIX_COLORS["na"], markersize=10, label="Not estimable in OLS"),
    ]
    fig.legend(handles=legend_handles, ncol=3, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 0.975))
    fig.tight_layout(rect=[0, 0, 1, 0.965])
    fig.savefig(OUT_DIR / "fig_section4_direction_matrix.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    comparable = int(merged["direction_match"].notna().sum())
    matches = int(merged["direction_match"].fillna(False).sum())
    urban_rural = merged[merged["group"] == "urban_rural"]["direction_match"]
    income_q = merged[merged["group"] == "income_quintile"]["direction_match"]
    metrics = {
        "matrix_comparable": comparable,
        "matrix_matches": matches,
        "matrix_match_rate": matches / comparable if comparable else math.nan,
        "matrix_urban_matches": int(urban_rural.fillna(False).sum()),
        "matrix_urban_comparable": int(urban_rural.notna().sum()),
        "matrix_income_matches": int(income_q.fillna(False).sum()),
        "matrix_income_comparable": int(income_q.notna().sum()),
    }
    return metrics


def statsmodels_fit(formula: str, data: pd.DataFrame):
    import statsmodels.formula.api as smf

    return smf.ols(formula, data=data).fit(cov_type="HC3")


def table_unified_comparison() -> dict[str, float]:
    baseline = pd.read_csv(ROOT / "outputs" / "2B" / "table_2b4_baseline_comparison.csv")
    t1_eval = pd.read_csv(ROOT / "outputs" / "2B" / "LLM" / "table_b3a_t1_eval.csv")
    t1_preds = pd.read_csv(ROOT / "outputs" / "2B" / "LLM" / "b3a_t1_predictions.csv")

    kappa_map = {}
    for var in ["h5103", "h5104", "h5105"]:
        true = t1_preds[f"{var}_true"].astype(int)
        pred = t1_preds[f"{var}_pred"].astype(int)
        kappa_map[var] = float(cohen_kappa_score(true, pred, weights="quadratic"))

    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Unified Baseline Comparison: Static Fit}",
        r"\label{tab:unified_comparison}",
        r"\small",
        r"\begin{tabular}{llcccc}",
        r"\toprule",
        r"Model & Outcome & $N$ & Accuracy & Quad.\ $\kappa$ & JSD \\",
        r"\midrule",
    ]
    rows = []
    for var in ["h5103", "h5104", "h5105"]:
        b = baseline[baseline["Target"] == var].iloc[0]
        t = t1_eval[t1_eval["variable"] == var].iloc[0]
        rows.extend(
            [
                ("B1 Ordered Logit", var, int(b["N_test"]), float(b["B1_accuracy"]), float(b["B1_kappa"]), float(b["B1_JSD"])),
                ("B2 XGBoost", var, int(b["N_test"]), float(b["B2_accuracy"]), float(b["B2_kappa"]), float(b["B2_JSD"])),
                ("B3a LLM", var, int(t["n_valid"]), float(t["Accuracy"]), float(kappa_map[var]), float(t["JSD"])),
            ]
        )
    for idx, row in enumerate(rows):
        model, var, n_obs, acc, kappa, jsd = row
        lines.append(f"{model} & {var} & {n_obs:,} & {acc:.3f} & {kappa:.3f} & {jsd:.3f} \\\\")
        if idx in {2, 5}:
            lines.append(r"\midrule")
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\vspace{0.4em}",
            r"\begin{minipage}{0.95\textwidth}",
            r"\footnotesize Notes: B1 and B2 are evaluated on variable-specific 70/30 holdout test sets from the 2019 cross-section ($N=10{,}294$ for \texttt{h5103}, $N=10{,}288$ for \texttt{h5104}, and $N=10{,}239$ for \texttt{h5105}). B3a uses a separate random sample of 200 LLM agents. JSD denotes Jensen--Shannon divergence between predicted and empirical score distributions.",
            r"\end{minipage}",
            r"\end{table}",
        ]
    )
    (OUT_DIR / "table_section5_unified_comparison.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {
        "b3a_h5105_kappa": kappa_map["h5105"],
    }


def figure_section5_distribution_comparison() -> dict[str, float]:
    baseline_df = make_b1_predictions_for_distribution()
    llm_preds = pd.read_csv(ROOT / "outputs" / "2B" / "LLM" / "b3a_t1_predictions.csv")
    df_full = pd.read_csv(DATA_FULL)

    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.8))
    colors = {"B0": "#4C72B0", "B1": "#DD8452", "B3a": "#C44E52"}

    for ax, var in zip(axes, ["h5103", "h5104", "h5105"]):
        true_full = df_full[var].dropna().astype(int)
        true_full = true_full[true_full.isin([1, 2, 3, 4, 5])]
        b0 = true_full.value_counts(normalize=True).reindex([1, 2, 3, 4, 5], fill_value=0.0)
        b1 = baseline_df[f"{var}_pred"].value_counts(normalize=True).reindex([1, 2, 3, 4, 5], fill_value=0.0)
        b3 = llm_preds[f"{var}_pred"].value_counts(normalize=True).reindex([1, 2, 3, 4, 5], fill_value=0.0)

        x = np.arange(5)
        w = 0.25
        ax.bar(x - w, b0.values * 100.0, width=w, color=colors["B0"], label="B0 Ground truth")
        ax.bar(x, b1.values * 100.0, width=w, color=colors["B1"], label="B1 Ordered Logit")
        ax.bar(x + w, b3.values * 100.0, width=w, color=colors["B3a"], label="B3a LLM")
        ax.set_xticks(x)
        ax.set_xticklabels([str(v) for v in [1, 2, 3, 4, 5]])
        ax.set_xlabel("Likert score")
        ax.set_ylabel("Share (%)")
        ax.set_title(var)
        ax.grid(axis="y", linestyle="--", alpha=0.25)
        ax.set_axisbelow(True)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.02), frameon=False)
    fig.suptitle("Distribution Comparison: B0 vs. B1 vs. B3a", y=1.08, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_section5_distribution_comparison.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    t3 = pd.read_csv(ROOT / "outputs" / "2B" / "LLM" / "table_b3a_t3_eval.csv")
    delta = t3[t3["tag"].str.startswith("Delta")].iloc[0]
    return {
        "task3_jsd_improvement": float(delta["JSD"]),
        "task3_accuracy_improvement": float(delta["Accuracy"]),
    }


def make_b1_predictions_for_distribution() -> pd.DataFrame:
    df = pd.read_csv(DATA_FULL).copy()
    for col in ["total_income_19", "total_asset_19", "total_consump_19", "total_debt_19"]:
        arr = df[col].values.copy().astype(float)
        valid = ~np.isnan(arr)
        arr[valid] = winsorize(arr[valid], limits=[0.01, 0.01])
        df[col] = arr

    df["log_income"] = np.log(df["total_income_19"].clip(lower=0) + 1)
    df["log_asset"] = np.log(df["total_asset_19"].clip(lower=0) + 1)
    df["log_consump"] = np.log(df["total_consump_19"].clip(lower=0) + 1)
    df["has_debt"] = (df["total_debt_19"] > 0).astype(int)
    region_dummies = pd.get_dummies(df["region"], prefix="region", drop_first=True).astype(int)
    df = pd.concat([df, region_dummies], axis=1)

    controls = [
        "age_19",
        "sex_19",
        "edu_19",
        "rural",
        "region_2",
        "region_3",
        "region_4",
        "city_level",
        "log_income",
        "log_asset",
        "log_consump",
        "has_debt",
        "h3104",
    ]

    result_frames = []
    for target in ["h5103", "h5104", "h5105"]:
        feat = controls.copy()
        if target == "h5105":
            feat = feat + ["h5104"]
        sub = df[[target] + feat].dropna().copy()
        sub = sub[sub[target].isin([1, 2, 3, 4, 5])]
        if target == "h5105":
            sub = sub[sub["h5104"].isin([1, 2, 3, 4, 5])]
        idx = np.arange(len(sub))
        from sklearn.model_selection import train_test_split

        idx_train, idx_test = train_test_split(idx, test_size=0.3, random_state=42)
        y_train = sub[target].iloc[idx_train].astype(int)
        X_train = sub[feat].iloc[idx_train]
        X_test = sub[feat].iloc[idx_test]
        model = OrderedModel(y_train, X_train, distr="logit")
        fit = model.fit(method="bfgs", disp=False, maxiter=500)
        pred_probs = fit.predict(exog=X_test)
        pred_idx = np.argmax(pred_probs, axis=1)
        categories = np.sort(y_train.unique())
        pred_labels = categories[pred_idx]
        frame = pd.DataFrame({"obs_index": sub.iloc[idx_test].index.values, f"{target}_pred": pred_labels})
        result_frames.append(frame)

    merged = result_frames[0]
    for frame in result_frames[1:]:
        merged = merged.merge(frame, on="obs_index", how="outer")
    return merged


def sampling_note_metrics() -> dict[str, float]:
    raw = pd.read_csv(ROOT / "outputs" / "2B" / "LLM" / "table_b3a_sampling.csv")
    raw.columns = ["dimension", "variable", "test", "p_value", "warn"]
    return {
        "sampling_min_p": float(raw["p_value"].min()),
        "sampling_max_p": float(raw["p_value"].max()),
    }


def build_metrics_file(*metric_dicts: dict[str, float]) -> None:
    merged = {}
    for metric_dict in metric_dicts:
        merged.update(metric_dict)
    (OUT_DIR / "report_metrics.json").write_text(json.dumps(merged, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main() -> None:
    ensure_dirs()
    copy_source_assets()

    df_full = pd.read_csv(DATA_FULL)
    df_track = pd.read_csv(DATA_TRACK)

    summary_metrics = table_summary_stats(df_full, df_track)
    figure_b0_outcomes(df_full)
    figure_b0_consumption(df_full)
    table_ordered_logit_selected()
    section3_metrics = figure_section3_consumption()
    shock_metrics = table_shock_sizes(df_track)
    main_effect_metrics = table_main_effects()
    matrix_metrics = figure_section4_direction_matrix(df_track)
    unified_metrics = table_unified_comparison()
    section5_metrics = figure_section5_distribution_comparison()
    sampling_metrics = sampling_note_metrics()

    build_metrics_file(
        summary_metrics,
        section3_metrics,
        shock_metrics,
        main_effect_metrics,
        matrix_metrics,
        unified_metrics,
        section5_metrics,
        sampling_metrics,
    )
    print(f"Saved report assets to {OUT_DIR}")


if __name__ == "__main__":
    main()
