"""
Step 2D baseline: predictive benchmark on tracking-sample shock tasks.

This module mirrors the shock-specific sampling design from Step 2D, but uses
holdout prediction to compare Ordered Logit and XGBoost on the same task:
    - sample: tracking households only
    - treated: single-shock-only households for one focal negative shock
    - control: strict no-event households
    - targets: h5103, h5104, h5105
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
from sklearn.metrics import accuracy_score, cohen_kappa_score
from sklearn.model_selection import GridSearchCV, train_test_split
from statsmodels.miscmodels.ordinal_model import OrderedModel
from xgboost import XGBClassifier


warnings.filterwarnings("ignore", category=UserWarning)


BASE_DIR = Path(__file__).resolve().parents[3]
DATA_PATH = BASE_DIR / "Data-panel" / "master_panel_tracking.csv"
OUT_DIR = BASE_DIR / "outputs" / "2D" / "baseline"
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


SHOCK_SPECS = [
    ("disaster", "Natural disaster", "pure_disaster", 1),
    ("manmade", "Man-made shock", "pure_manmade", 2),
    ("illness", "Serious illness", "pure_illness", 3),
    ("econ", "Economic deterioration", "pure_econ", 4),
]
TARGETS = ["h5103", "h5104", "h5105"]
TARGET_LABELS = {
    "h5103": "Income-expense balance",
    "h5104": "Perceived income change",
    "h5105": "Perceived consumption change",
}

LOG_CONTROL_SOURCE = ["total_income_17", "total_asset_17", "total_debt_17", "total_consump_17"]
NUMERIC_CONTROLS = [
    "log_total_income_17",
    "log_total_asset_17",
    "log_total_debt_17",
    "log_total_consump_17",
    "h3104",
    "rural_17",
    "age_17",
    "edu_17",
]
REGION_DUMMIES = ["region_2", "region_3", "region_4"]
BASE_FEATURES = NUMERIC_CONTROLS + REGION_DUMMIES

TEST_SIZE = 0.30
RANDOM_STATE = 42
MIN_TREATED = 20
FOCAL_SHOCK_YEAR = 2018
TREATED_YEAR_RULE = f"shock_year=={FOCAL_SHOCK_YEAR}"
XGB_PARAM_GRID = {
    "n_estimators": [100, 200],
    "max_depth": [3, 5],
    "learning_rate": [0.05, 0.10],
}


def print_separator(title: str) -> None:
    """Print a readable console section divider."""
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


def compute_jsd(true_labels: np.ndarray, pred_labels: np.ndarray) -> float:
    """Compute the squared Jensen-Shannon divergence on class distributions."""
    classes = np.sort(np.unique(np.concatenate([true_labels, pred_labels])))
    eps = 1e-10
    true_dist = np.array([(true_labels == c).mean() for c in classes], dtype=float)
    pred_dist = np.array([(pred_labels == c).mean() for c in classes], dtype=float)
    true_dist = np.maximum(true_dist, eps)
    pred_dist = np.maximum(pred_dist, eps)
    true_dist /= true_dist.sum()
    pred_dist /= pred_dist.sum()
    return float(jensenshannon(true_dist, pred_dist) ** 2)


def encode_by_training_labels(
    y_train: pd.Series,
    y_test: pd.Series,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Encode labels to 0..K-1 using training categories only."""
    train_classes = np.sort(y_train.unique())
    label_to_index = {label: idx for idx, label in enumerate(train_classes)}
    y_train_enc = y_train.map(label_to_index)
    y_test_enc = y_test.map(label_to_index)
    if y_train_enc.isna().any() or y_test_enc.isna().any():
        raise ValueError("Test labels contain classes not seen in training data.")
    return train_classes, y_train_enc.astype(int).values, y_test_enc.astype(int).values


def build_tracking_design(df: pd.DataFrame) -> pd.DataFrame:
    """Construct the Step 2D shock and control definitions."""
    for _, _, pure_col, shock_idx in SHOCK_SPECS:
        treat_col = f"treat_{pure_col.replace('pure_', '')}"
        df[treat_col] = (
            (df[f"h3117_{shock_idx}_mc"] == 1) & (df[f"h3117_exinteger{shock_idx}"] == FOCAL_SHOCK_YEAR)
        ).astype(int)

    df["treat_windfall"] = (
        (df["h3117_5_mc"] == 1) & (df["h3117_exinteger5"] > 2017)
    ).astype(int)

    negative_cols = [f"treat_{spec[0]}" for spec in SHOCK_SPECS]
    df["n_negative_shocks"] = df[negative_cols].sum(axis=1)
    df["strict_no_event"] = (
        (df["n_negative_shocks"] == 0) & (df["treat_windfall"] == 0)
    ).astype(int)

    for shock_key, _, pure_col, _ in SHOCK_SPECS:
        treat_col = f"treat_{shock_key}"
        df[pure_col] = (
            (df[treat_col] == 1)
            & (df["n_negative_shocks"] == 1)
            & (df["treat_windfall"] == 0)
        ).astype(int)

    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create log controls and region dummies used by both models."""
    for source_col in LOG_CONTROL_SOURCE:
        df[f"log_{source_col}"] = np.log1p(df[source_col].clip(lower=0))

    region_dummies = pd.get_dummies(df["region"], prefix="region", drop_first=True).astype(int)
    df = pd.concat([df, region_dummies], axis=1)
    for dummy_col in REGION_DUMMIES:
        if dummy_col not in df.columns:
            df[dummy_col] = 0
    return df


def build_task_sample(
    df: pd.DataFrame,
    target: str,
    pure_col: str,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Build the shared treated-vs-control sample for one shock-target task."""
    feature_cols = BASE_FEATURES + [pure_col]
    mask = (df[pure_col] == 1) | (df["strict_no_event"] == 1)
    sub = df.loc[mask, [target] + feature_cols + ["strict_no_event"]].dropna().copy()
    sub = sub[sub[target].isin([1, 2, 3, 4, 5])].copy()

    meta = {
        "n_total": int(sub.shape[0]),
        "n_treat": int(sub[pure_col].sum()),
        "n_control": int(sub["strict_no_event"].sum()),
        "n_valid_classes": int(sub[target].nunique()),
        "classes": ",".join(str(v) for v in sorted(sub[target].unique())),
        "feature_cols": feature_cols,
    }
    return sub, meta


def split_task_sample(y: pd.Series) -> tuple[np.ndarray, np.ndarray, bool, str]:
    """Split one task into train and test indices with a documented fallback."""
    idx = np.arange(len(y))
    stratified = False
    split_note = "unstratified"

    value_counts = y.value_counts()
    candidate_stratify = y if value_counts.min() >= 2 and y.nunique() >= 2 else None

    if candidate_stratify is not None:
        try:
            idx_train, idx_test = train_test_split(
                idx,
                test_size=TEST_SIZE,
                random_state=RANDOM_STATE,
                stratify=candidate_stratify,
            )
            return idx_train, idx_test, True, "stratified"
        except ValueError as exc:
            split_note = f"unstratified_fallback:{exc}"

    idx_train, idx_test = train_test_split(
        idx,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=None,
    )
    return idx_train, idx_test, stratified, split_note


def ordered_logit_metrics(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict[str, object]:
    """Fit Ordered Logit and return holdout metrics."""
    model = OrderedModel(y_train.astype(int), X_train, distr="logit")
    result = model.fit(method="bfgs", disp=False, maxiter=500)
    pred_probs = np.asarray(result.predict(exog=X_test))
    train_classes = np.sort(y_train.unique())
    pred_idx = np.argmax(pred_probs, axis=1)
    pred_labels = train_classes[pred_idx]
    true_labels = y_test.values

    return {
        "accuracy": round(float(accuracy_score(true_labels, pred_labels)), 4),
        "kappa_quadratic": round(float(cohen_kappa_score(true_labels, pred_labels, weights="quadratic")), 4),
        "jsd": round(compute_jsd(true_labels, pred_labels), 6),
        "status": "ok",
    }


def xgboost_metrics(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict[str, object]:
    """Fit tuned XGBoost and return holdout metrics."""
    class_values, y_train_enc, y_test_enc = encode_by_training_labels(y_train, y_test)
    base_clf = XGBClassifier(
        objective="multi:softprob",
        num_class=len(class_values),
        eval_metric="mlogloss",
        use_label_encoder=False,
        verbosity=0,
        random_state=RANDOM_STATE,
    )
    search = GridSearchCV(
        estimator=base_clf,
        param_grid=XGB_PARAM_GRID,
        cv=3,
        scoring="accuracy",
        n_jobs=1,
        verbose=0,
    )
    search.fit(X_train.values, y_train_enc)
    best = search.best_estimator_
    pred_enc = best.predict(X_test.values)
    pred_labels = class_values[pred_enc]
    true_labels = class_values[y_test_enc]

    return {
        "accuracy": round(float(accuracy_score(true_labels, pred_labels)), 4),
        "kappa_quadratic": round(float(cohen_kappa_score(true_labels, pred_labels, weights="quadratic")), 4),
        "jsd": round(compute_jsd(true_labels, pred_labels), 6),
        "best_params": json.dumps(search.best_params_, sort_keys=True),
        "status": "ok",
    }


def build_output_readme(manifest: pd.DataFrame) -> str:
    """Create a compact README for the baseline output folder."""
    ran = int((manifest["task_status"] == "ok").sum())
    skipped = int((manifest["task_status"] != "ok").sum())
    return (
        "# 2D Baseline Outputs\n\n"
        "This folder stores the predictive benchmark for Step 2D.\n\n"
        "## Design\n\n"
        "- Data: `Data-panel/master_panel_tracking.csv`\n"
        "- Treated sample: single-shock-only households for one focal negative shock\n"
        f"- Treated shock-year rule: `{TREATED_YEAR_RULE}`\n"
        "- Control sample: strict no-event households\n"
        "- Targets: `h5103`, `h5104`, `h5105`\n"
        "- Models: Ordered Logit and XGBoost\n"
        f"- Split: 70/30 holdout with `random_state={RANDOM_STATE}`\n\n"
        "## Files\n\n"
        "- `table_2d_baseline_ordered_logit_metrics.csv`\n"
        "- `table_2d_baseline_xgboost_metrics.csv`\n"
        "- `table_2d_baseline_comparison.csv`\n"
        "- `table_2d_baseline_run_manifest.csv`\n"
        "- `fig_2d_baseline_model_comparison.png`\n\n"
        "## Run Summary\n\n"
        f"- Tasks completed: {ran}\n"
        f"- Tasks skipped or failed: {skipped}\n"
    )


def draw_heatmap(
    ax: plt.Axes,
    data: pd.DataFrame,
    title: str,
    cmap_name: str,
    lower_is_better: bool = False,
) -> None:
    """Draw one annotated heatmap with explicit N/A cells."""
    matrix = data.values.astype(float)
    masked = np.ma.masked_invalid(matrix)
    cmap = matplotlib.colormaps.get_cmap(cmap_name).copy()
    cmap.set_bad(color="#D9D9D9")

    valid_values = masked.compressed()
    if valid_values.size == 0:
        vmin, vmax = 0.0, 1.0
    else:
        vmin, vmax = float(valid_values.min()), float(valid_values.max())
        if vmin == vmax:
            vmax = vmin + 1e-6

    image = ax.imshow(masked, aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_title(title, fontweight="bold")
    ax.set_xticks(np.arange(data.shape[1]))
    ax.set_xticklabels(data.columns)
    ax.set_yticks(np.arange(data.shape[0]))
    ax.set_yticklabels(data.index)

    for row_idx in range(data.shape[0]):
        for col_idx in range(data.shape[1]):
            value = data.iloc[row_idx, col_idx]
            if pd.isna(value):
                label = "N/A"
                color = "black"
            else:
                label = f"{value:.3f}"
                midpoint = (vmin + vmax) / 2
                if lower_is_better:
                    color = "white" if value < midpoint else "black"
                else:
                    color = "white" if value > midpoint else "black"
            ax.text(col_idx, row_idx, label, ha="center", va="center", fontsize=8, color=color)

    for edge in np.arange(-0.5, data.shape[0], 1):
        ax.axhline(edge, color="white", linewidth=0.6)
    for edge in np.arange(-0.5, data.shape[1], 1):
        ax.axvline(edge, color="white", linewidth=0.6)

    plt.colorbar(image, ax=ax, fraction=0.046, pad=0.04)


print_separator("Step 2D baseline predictive benchmark")

df = pd.read_csv(DATA_PATH)
df = build_tracking_design(df)
df = add_features(df)
print(f"Loaded tracking sample: {len(df):,} rows x {df.shape[1]} columns")

ordered_rows: list[dict[str, object]] = []
xgb_rows: list[dict[str, object]] = []
comparison_rows: list[dict[str, object]] = []
manifest_rows: list[dict[str, object]] = []

for shock_key, shock_label, pure_col, _ in SHOCK_SPECS:
    print_separator(f"Shock task: {shock_label}")

    for target in TARGETS:
        sub, meta = build_task_sample(df, target, pure_col)
        y_all = sub[target].astype(int)
        feature_cols = meta["feature_cols"]
        task_status = "ok"
        skip_reason = ""
        split_stratified = False
        split_note = "not_run"
        ordered_result: dict[str, object] | None = None
        xgb_result: dict[str, object] | None = None

        if meta["n_treat"] < MIN_TREATED:
            task_status = "skipped"
            skip_reason = f"n_treat<{MIN_TREATED}"
        elif meta["n_valid_classes"] < 2:
            task_status = "skipped"
            skip_reason = "fewer_than_two_valid_classes"
        else:
            idx_train, idx_test, split_stratified, split_note = split_task_sample(y_all)
            train_classes = np.unique(y_all.iloc[idx_train])
            test_classes = np.unique(y_all.iloc[idx_test])

            if train_classes.size < 2:
                task_status = "skipped"
                skip_reason = "train_split_has_fewer_than_two_classes"
            elif test_classes.size < 2:
                task_status = "skipped"
                skip_reason = "test_split_has_fewer_than_two_classes"
            else:
                X_all = sub[feature_cols].copy()
                X_train = X_all.iloc[idx_train].reset_index(drop=True)
                X_test = X_all.iloc[idx_test].reset_index(drop=True)
                y_train = y_all.iloc[idx_train].reset_index(drop=True)
                y_test = y_all.iloc[idx_test].reset_index(drop=True)

                try:
                    ordered_result = ordered_logit_metrics(X_train, y_train, X_test, y_test)
                except Exception as exc:
                    ordered_result = {
                        "accuracy": np.nan,
                        "kappa_quadratic": np.nan,
                        "jsd": np.nan,
                        "status": f"failed:{type(exc).__name__}",
                    }

                try:
                    xgb_result = xgboost_metrics(X_train, y_train, X_test, y_test)
                except Exception as exc:
                    xgb_result = {
                        "accuracy": np.nan,
                        "kappa_quadratic": np.nan,
                        "jsd": np.nan,
                        "best_params": "",
                        "status": f"failed:{type(exc).__name__}",
                    }

        manifest_rows.append(
            {
                "shock": shock_key,
                "shock_label": shock_label,
                "target": target,
                "target_label": TARGET_LABELS[target],
                "pure_col": pure_col,
                "treated_year_rule": TREATED_YEAR_RULE,
                "n_total": meta["n_total"],
                "n_treat": meta["n_treat"],
                "n_control": meta["n_control"],
                "valid_classes": meta["classes"],
                "task_status": task_status,
                "skip_reason": skip_reason,
                "split_stratified": split_stratified,
                "split_note": split_note,
                "n_train": int(len(idx_train)) if task_status == "ok" else np.nan,
                "n_test": int(len(idx_test)) if task_status == "ok" else np.nan,
                "ordered_logit_status": ordered_result["status"] if ordered_result is not None else "not_run",
                "xgboost_status": xgb_result["status"] if xgb_result is not None else "not_run",
            }
        )

        if task_status != "ok":
            print(
                f"  {target}: skipped | treated={meta['n_treat']} "
                f"| total={meta['n_total']} | reason={skip_reason}"
            )
            ordered_rows.append(
                {
                    "shock": shock_key,
                    "shock_label": shock_label,
                    "target": target,
                    "target_label": TARGET_LABELS[target],
                    "treated_year_rule": TREATED_YEAR_RULE,
                    "n_total": meta["n_total"],
                    "n_treat": meta["n_treat"],
                    "n_control": meta["n_control"],
                    "n_train": np.nan,
                    "n_test": np.nan,
                    "accuracy": np.nan,
                    "kappa_quadratic": np.nan,
                    "jsd": np.nan,
                    "status": "skipped",
                }
            )
            xgb_rows.append(
                {
                    "shock": shock_key,
                    "shock_label": shock_label,
                    "target": target,
                    "target_label": TARGET_LABELS[target],
                    "treated_year_rule": TREATED_YEAR_RULE,
                    "n_total": meta["n_total"],
                    "n_treat": meta["n_treat"],
                    "n_control": meta["n_control"],
                    "n_train": np.nan,
                    "n_test": np.nan,
                    "accuracy": np.nan,
                    "kappa_quadratic": np.nan,
                    "jsd": np.nan,
                    "best_params": "",
                    "status": "skipped",
                }
            )
            comparison_rows.append(
                {
                    "shock": shock_key,
                    "shock_label": shock_label,
                    "target": target,
                    "target_label": TARGET_LABELS[target],
                    "treated_year_rule": TREATED_YEAR_RULE,
                    "n_train": np.nan,
                    "n_test": np.nan,
                    "B1_accuracy": np.nan,
                    "B1_kappa": np.nan,
                    "B1_JSD": np.nan,
                    "B2_accuracy": np.nan,
                    "B2_kappa": np.nan,
                    "B2_JSD": np.nan,
                }
            )
            continue

        print(
            f"  {target}: total={meta['n_total']:,}, treated={meta['n_treat']:,}, control={meta['n_control']:,}, "
            f"train={len(idx_train):,}, test={len(idx_test):,}, split={split_note}"
        )

        ordered_rows.append(
            {
                "shock": shock_key,
                "shock_label": shock_label,
                "target": target,
                "target_label": TARGET_LABELS[target],
                "treated_year_rule": TREATED_YEAR_RULE,
                "n_total": meta["n_total"],
                "n_treat": meta["n_treat"],
                "n_control": meta["n_control"],
                "n_train": len(idx_train),
                "n_test": len(idx_test),
                "accuracy": ordered_result["accuracy"],
                "kappa_quadratic": ordered_result["kappa_quadratic"],
                "jsd": ordered_result["jsd"],
                "status": ordered_result["status"],
            }
        )

        xgb_rows.append(
            {
                "shock": shock_key,
                "shock_label": shock_label,
                "target": target,
                "target_label": TARGET_LABELS[target],
                "treated_year_rule": TREATED_YEAR_RULE,
                "n_total": meta["n_total"],
                "n_treat": meta["n_treat"],
                "n_control": meta["n_control"],
                "n_train": len(idx_train),
                "n_test": len(idx_test),
                "accuracy": xgb_result["accuracy"],
                "kappa_quadratic": xgb_result["kappa_quadratic"],
                "jsd": xgb_result["jsd"],
                "best_params": xgb_result["best_params"],
                "status": xgb_result["status"],
            }
        )

        comparison_rows.append(
            {
                "shock": shock_key,
                "shock_label": shock_label,
                "target": target,
                "target_label": TARGET_LABELS[target],
                "treated_year_rule": TREATED_YEAR_RULE,
                "n_train": len(idx_train),
                "n_test": len(idx_test),
                "B1_accuracy": ordered_result["accuracy"],
                "B1_kappa": ordered_result["kappa_quadratic"],
                "B1_JSD": ordered_result["jsd"],
                "B2_accuracy": xgb_result["accuracy"],
                "B2_kappa": xgb_result["kappa_quadratic"],
                "B2_JSD": xgb_result["jsd"],
            }
        )

        print(
            f"    Ordered Logit: Acc={ordered_result['accuracy']}, "
            f"Kappa={ordered_result['kappa_quadratic']}, JSD={ordered_result['jsd']}"
        )
        print(
            f"    XGBoost:       Acc={xgb_result['accuracy']}, "
            f"Kappa={xgb_result['kappa_quadratic']}, JSD={xgb_result['jsd']}"
        )


ordered_df = pd.DataFrame(ordered_rows)
xgb_df = pd.DataFrame(xgb_rows)
comparison_df = pd.DataFrame(comparison_rows)
manifest_df = pd.DataFrame(manifest_rows)

ordered_df.to_csv(OUT_DIR / "table_2d_baseline_ordered_logit_metrics.csv", index=False)
xgb_df.to_csv(OUT_DIR / "table_2d_baseline_xgboost_metrics.csv", index=False)
comparison_df.to_csv(OUT_DIR / "table_2d_baseline_comparison.csv", index=False)
manifest_df.to_csv(OUT_DIR / "table_2d_baseline_run_manifest.csv", index=False)

print_separator("Saved tables")
print("  table_2d_baseline_ordered_logit_metrics.csv")
print("  table_2d_baseline_xgboost_metrics.csv")
print("  table_2d_baseline_comparison.csv")
print("  table_2d_baseline_run_manifest.csv")


shock_order = [spec[0] for spec in SHOCK_SPECS]
shock_label_map = {spec[0]: spec[1] for spec in SHOCK_SPECS}


def heatmap_frame(df_metric: pd.DataFrame, value_col: str) -> pd.DataFrame:
    """Reshape one metric table to shock x target layout."""
    wide = df_metric.pivot(index="shock", columns="target", values=value_col).reindex(index=shock_order, columns=TARGETS)
    wide.index = [shock_label_map[idx] for idx in wide.index]
    return wide


fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle(
    "Figure 2D-Baseline: Holdout Model Comparison by Shock Task\n"
    "Tracking sample; single-shock treated households vs strict no-event control",
    fontsize=13,
    fontweight="bold",
    y=0.98,
)

draw_heatmap(
    axes[0, 0],
    heatmap_frame(ordered_df, "accuracy"),
    "Ordered Logit: Accuracy",
    cmap_name="YlGn",
    lower_is_better=False,
)
draw_heatmap(
    axes[0, 1],
    heatmap_frame(ordered_df, "jsd"),
    "Ordered Logit: JSD (lower is better)",
    cmap_name="YlGn_r",
    lower_is_better=True,
)
draw_heatmap(
    axes[1, 0],
    heatmap_frame(xgb_df, "accuracy"),
    "XGBoost: Accuracy",
    cmap_name="YlGn",
    lower_is_better=False,
)
draw_heatmap(
    axes[1, 1],
    heatmap_frame(xgb_df, "jsd"),
    "XGBoost: JSD (lower is better)",
    cmap_name="YlGn_r",
    lower_is_better=True,
)

plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.savefig(OUT_DIR / "fig_2d_baseline_model_comparison.png", dpi=200, bbox_inches="tight")
plt.close(fig)
print("  fig_2d_baseline_model_comparison.png")


(OUT_DIR / "README.md").write_text(build_output_readme(manifest_df), encoding="utf-8")
print("  README.md")

print_separator("Completed files")
for path in sorted(OUT_DIR.glob("*")):
    print(f"  {path.name} ({path.stat().st_size / 1024:.1f} KB)")
