"""
Step 2B: Static Fitting Analysis
CHFS 2019 household survey data
Models: Ordered Logit (B1) and XGBoost (B2) baseline performance

Notes:
  - gender_19 → sex_19 (actual column name in master_panel.csv)
  - hukou_19 NOT in dataset — skipped entirely
  - has_debt derived from total_debt_19 > 0
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from scipy import stats
from scipy.stats import spearmanr
from scipy.stats.mstats import winsorize
from scipy.spatial.distance import jensenshannon
import os
import warnings
# Suppress only the known-safe Hessian inversion warning from statsmodels;
# leave all other warnings visible for debugging.
warnings.filterwarnings('ignore', message='Inverting hessian failed',
                        category=UserWarning)

# ── Setup ──────────────────────────────────────────────────────────────────────
# ── Configure project root here ────────────────────────────────────────────────
BASE = "/Users/zousirui/Desktop/LLM-Calibrate"
OUT  = f"{BASE}/outputs/2B"
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'axes.titlesize': 11,
    'axes.labelsize': 10,
    'xtick.labelsize': 8,
    'ytick.labelsize': 9,
    'legend.fontsize': 9,
})
COLORS = plt.cm.tab10.colors

# ── Load & Prepare Data ────────────────────────────────────────────────────────
print("Loading data...")
df = pd.read_csv(f"{BASE}/Data-panel/master_panel.csv")
print(f"Loaded: {len(df):,} rows × {df.shape[1]} columns")

# Winsorize continuous vars at 1%/99%
for col in ['total_income_19', 'total_asset_19', 'total_consump_19', 'total_debt_19']:
    arr = df[col].values.copy().astype(float)
    valid = ~np.isnan(arr)
    arr[valid] = winsorize(arr[valid], limits=[0.01, 0.01])
    df[col] = arr

# Derived features
df['log_income']  = np.log(df['total_income_19'].clip(lower=0) + 1)
df['log_asset']   = np.log(df['total_asset_19'].clip(lower=0) + 1)
df['log_consump'] = np.log(df['total_consump_19'].clip(lower=0) + 1)
df['has_debt']    = (df['total_debt_19'] > 0).astype(int)

# Dummy-encode region (nominal: 1=East, 2=Central, 3=West, 4=Northeast)
# Treating region as continuous implies a spurious linear ordering — use dummies instead.
# region_1 (East) is the omitted baseline.
region_dummies = pd.get_dummies(df['region'], prefix='region', drop_first=True).astype(int)
df = pd.concat([df, region_dummies], axis=1)

# Income quintile (for subgroup analysis)
df_inc_valid = df[df['total_income_19'].notna() & (df['total_income_19'] >= 0)].copy()
df['income_q'] = np.nan
df.loc[df_inc_valid.index, 'income_q'] = pd.qcut(
    df_inc_valid['total_income_19'], 5, labels=[1, 2, 3, 4, 5]
).astype(float)

CONTROLS = ['age_19', 'sex_19', 'edu_19', 'rural', 'region_2', 'region_3', 'region_4',
            'city_level', 'log_income', 'log_asset', 'log_consump', 'has_debt', 'h3104']
# Note: region encoded as dummies (region_2/3/4; baseline = East/region_1).
#       city_level (1/2/3-tier) kept ordinal — it has a natural ordering.

print(f"Controls: {CONTROLS}")
print(f"income_q distribution:\n{df['income_q'].value_counts().sort_index()}")


# ══════════════════════════════════════════════════════════════════════════════
# Section 2B-1: h5104 × h5105 Cross-tabulation
# ══════════════════════════════════════════════════════════════════════════════
print("\n── Section 2B-1: h5104 × h5105 Cross-tabulation ──")

def section_2b1():
    sub = df[['h5104', 'h5105', 'rural', 'region', 'income_q']].dropna(subset=['h5104', 'h5105'])
    sub = sub[sub['h5104'].isin([1,2,3,4,5]) & sub['h5105'].isin([1,2,3,4,5])]
    print(f"  Cross-tab N = {len(sub):,}")

    # ── 2B-1a: Cross-frequency table ──────────────────────────────────────────
    ct_counts = pd.crosstab(sub['h5104'], sub['h5105'])
    ct_pct    = ct_counts.div(ct_counts.sum(axis=1), axis=0) * 100  # row %

    # Save CSV: counts and row percentages as separate files
    ct_counts.to_csv(f"{OUT}/table_2b1_crosstab.csv")
    ct_pct.round(2).to_csv(f"{OUT}/table_2b1_crosstab_pct.csv")
    print(f"  Saved: table_2b1_crosstab.csv (counts) + table_2b1_crosstab_pct.csv (row %)")

    # LaTeX
    tex_lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Table 2B-1: Cross-tabulation of h5104 $\times$ h5105 (Counts and Row \%) --- Income Change vs.\ 2016 by Consumption Change vs.\ 2016}",
        r"\label{tab:crosstab_h5104_h5105}",
        r"\small",
        r"\begin{tabular}{l" + "r" * len(ct_counts.columns) + "}",
        r"\toprule",
        r"h5104 $\backslash$ h5105 & " + " & ".join(str(c) for c in ct_counts.columns) + r" \\",
        r"\midrule",
    ]
    for idx_val in ct_counts.index:
        row_counts = [ct_counts.loc[idx_val, c] for c in ct_counts.columns]
        row_pct    = [ct_pct.loc[idx_val, c] for c in ct_pct.columns]
        cell_strs  = [f"{n} ({p:.1f}\\%)" for n, p in zip(row_counts, row_pct)]
        tex_lines.append(f"{idx_val} & " + " & ".join(cell_strs) + r" \\")
    tex_lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\begin{tablenotes}",
        r"\small",
        r"\item \textit{Notes:} Cells show count (row \%). h5104 = income change vs.\ 2016; h5105 = consumption change vs.\ 2016 (source: CHFS 2019 codebook).",
        r"\end{tablenotes}",
        r"\end{table}",
    ]
    with open(f"{OUT}/table_2b1_crosstab.tex", 'w') as f:
        f.write('\n'.join(tex_lines) + '\n')
    print(f"  Saved: table_2b1_crosstab.tex")

    # ── 2B-1b: Heatmap ────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.heatmap(ct_pct, annot=True, fmt='.1f', cmap='YlOrRd', ax=ax,
                linewidths=0.5, linecolor='white',
                cbar_kws={'label': 'Row %'})

    # Highlight diagonal cells with a border
    n_cats = len(ct_pct.index)
    for i in range(n_cats):
        ax.add_patch(plt.Rectangle((i, i), 1, 1, fill=False,
                                   edgecolor='navy', linewidth=2.5))

    ax.set_xlabel("h5105 (Consumption Change vs. 2016)")
    ax.set_ylabel("h5104 (Income Change vs. 2016)")
    ax.set_title("Figure 2B-1: h5104 × h5105 Row-Percentage Heatmap\n"
                 "Income change (rows) vs. Consumption change (cols); diagonal = consistent direction",
                 pad=10)
    plt.tight_layout()
    fig.savefig(f"{OUT}/fig_2b1_crosstab_heatmap.png", dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: fig_2b1_crosstab_heatmap.png")

    # ── 2B-1c: Spearman correlation by subgroup ───────────────────────────────
    results = []

    def add_spearman(label, mask=None):
        s = sub if mask is None else sub[mask]
        s = s.dropna(subset=['h5104', 'h5105'])
        if len(s) < 10:
            return
        r, p = spearmanr(s['h5104'], s['h5105'])
        results.append({'Subgroup': label, 'N': len(s),
                        'Spearman_r': round(r, 4), 'p_value': round(p, 4)})

    add_spearman("Full sample")
    add_spearman("Urban (rural=0)", sub['rural'] == 0)
    add_spearman("Rural (rural=1)", sub['rural'] == 1)
    for r_val in [1, 2, 3, 4]:
        add_spearman(f"Region {r_val}", sub['region'] == r_val)
    for q_val in [1, 2, 3, 4, 5]:
        add_spearman(f"Income Q{int(q_val)}", sub['income_q'] == q_val)

    df_sp = pd.DataFrame(results)
    df_sp.to_csv(f"{OUT}/table_2b1_spearman.csv", index=False)
    print(f"  Saved: table_2b1_spearman.csv")
    print(df_sp.to_string(index=False))


section_2b1()


# ══════════════════════════════════════════════════════════════════════════════
# Section 2B-2: Ordered Logit
# ══════════════════════════════════════════════════════════════════════════════
print("\n── Section 2B-2: Ordered Logit ──")

def section_2b2():
    from statsmodels.miscmodels.ordinal_model import OrderedModel

    models_spec = [
        ('h5103', CONTROLS,          'Model A (h5103)'),
        ('h5104', CONTROLS,          'Model B (h5104)'),
        ('h5105', CONTROLS + ['h5104'], 'Model C (h5105)'),
    ]

    ol_results  = {}   # store fitted results for B1 metrics
    coef_rows   = []
    model_stats = {}

    for target, features, model_name in models_spec:
        cols = [target] + features
        sub  = df[cols].dropna()
        sub  = sub[sub[target].isin([1,2,3,4,5])]
        # Drop h5104 invalid values for Model C
        if 'h5104' in features:
            sub = sub[sub['h5104'].isin([1,2,3,4,5])]
        print(f"  {model_name}: N = {len(sub):,}")

        y = sub[target].astype(int)
        X = sub[features]

        try:
            model  = OrderedModel(y, X, distr='logit')
            result = model.fit(method='bfgs', disp=False, maxiter=500)
        except Exception as e:
            print(f"  WARNING: {model_name} fit failed: {e}")
            continue

        ol_results[target] = (result, sub, features)

        # Pseudo-R² and AIC
        pseudo_r2 = 1 - result.llf / result.llnull
        aic       = result.aic
        model_stats[model_name] = {'pseudo_r2': pseudo_r2, 'aic': aic, 'n': len(sub)}
        print(f"  {model_name}: Pseudo-R²={pseudo_r2:.4f}, AIC={aic:.1f}")

        # Collect coefficients (exclude threshold params which end with '/')
        for param in result.params.index:
            if '/' in str(param):
                continue
            coef  = result.params[param]
            se    = result.bse[param]
            z     = result.tvalues[param]
            pval  = result.pvalues[param]
            ci_lo = coef - 1.96 * se
            ci_hi = coef + 1.96 * se
            coef_rows.append({
                'Model': model_name, 'Variable': param,
                'Coef': coef, 'SE': se, 'z': z, 'p': pval,
                'CI_lo': ci_lo, 'CI_hi': ci_hi,
            })

    # ── Regression table ───────────────────────────────────────────────────────
    df_coef = pd.DataFrame(coef_rows)
    df_coef.to_csv(f"{OUT}/table_2b2_ordered_logit.csv", index=False)
    print(f"  Saved: table_2b2_ordered_logit.csv")

    # LaTeX regression table
    model_names = [m[2] for m in models_spec if m[2] in df_coef['Model'].unique()]
    all_vars    = [v for v in CONTROLS + ['h5104'] if v not in ['h5104'] or True]
    # unique vars preserving order
    seen = set(); ordered_vars = []
    for v in CONTROLS + ['h5104']:
        if v not in seen:
            ordered_vars.append(v); seen.add(v)

    def fmt_cell(row, highlight=False):
        stars = ''
        if row['p'] < 0.01:   stars = '***'
        elif row['p'] < 0.05: stars = '**'
        elif row['p'] < 0.1:  stars = '*'
        coef_str = f"{row['Coef']:.3f}{stars}"
        se_str   = f"({row['SE']:.3f})"
        if highlight:
            coef_str = r"\textbf{" + coef_str + "}"
            se_str   = r"\textbf{" + se_str   + "}"
        return coef_str, se_str

    ncols = len(model_names)
    tex_lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Table 2B-2: Ordered Logit Results}",
        r"\label{tab:ordered_logit}",
        r"\small",
        r"\begin{tabular}{l" + "c" * ncols + "}",
        r"\toprule",
        r"& " + " & ".join(model_names) + r" \\",
        r"\midrule",
    ]

    for var in ordered_vars:
        coef_cells = []; se_cells = []
        for mn in model_names:
            sub_df = df_coef[(df_coef['Model'] == mn) & (df_coef['Variable'] == var)]
            if len(sub_df) == 0:
                coef_cells.append('—'); se_cells.append('')
            else:
                row = sub_df.iloc[0]
                highlight = (var == 'h5104' and mn == 'Model C (h5105)')
                c, s = fmt_cell(row, highlight=highlight)
                coef_cells.append(c); se_cells.append(s)
        var_disp = var.replace('_', r'\_')
        tex_lines.append(f"{var_disp} & " + " & ".join(coef_cells) + r" \\")
        tex_lines.append(f"& " + " & ".join(se_cells) + r" \\")

    tex_lines.append(r"\midrule")
    # Model stats rows
    tex_lines.append(r"Pseudo-$R^2$ & " +
                     " & ".join(f"{model_stats.get(mn,{}).get('pseudo_r2', np.nan):.4f}"
                                for mn in model_names) + r" \\")
    tex_lines.append(r"AIC & " +
                     " & ".join(f"{model_stats.get(mn,{}).get('aic', np.nan):.1f}"
                                for mn in model_names) + r" \\")
    tex_lines.append(r"$N$ & " +
                     " & ".join(f"{model_stats.get(mn,{}).get('n', 0):,}"
                                for mn in model_names) + r" \\")
    tex_lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\begin{tablenotes}",
        r"\small",
        r"\item \textit{Notes:} Standard errors in parentheses. "
        r"$^{*}p<0.1$, $^{**}p<0.05$, $^{***}p<0.01$. "
        r"\textbf{Bold} = h5104 coefficient in Model C (key predictor).",
        r"\end{tablenotes}",
        r"\end{table}",
    ]
    with open(f"{OUT}/table_2b2_ordered_logit.tex", 'w') as f:
        f.write('\n'.join(tex_lines) + '\n')
    print(f"  Saved: table_2b2_ordered_logit.tex")

    # ── Heterogeneity for Model C ──────────────────────────────────────────────
    target_c = 'h5103'  # actually we want h5105 for Model C
    target_c = 'h5105'
    features_c = CONTROLS + ['h5104']

    subgroups = []

    def fit_subgroup(label, mask):
        sub2 = df[mask][[target_c] + features_c].dropna()
        sub2 = sub2[sub2[target_c].isin([1,2,3,4,5]) & sub2['h5104'].isin([1,2,3,4,5])]
        if len(sub2) < 50:
            print(f"    Skipping {label}: N={len(sub2)}")
            return
        try:
            # Drop constant columns (cause "no constant in model" error in OrderedModel)
            feat_c = [f for f in features_c if sub2[f].nunique() > 1]
            model  = OrderedModel(sub2[target_c].astype(int), sub2[feat_c], distr='logit')
            result = model.fit(method='bfgs', disp=False, maxiter=500)
            if 'h5104' not in result.params.index:
                print(f"    {label}: h5104 not in params")
                return
            coef   = result.params['h5104']
            se     = result.bse['h5104']
            if np.isnan(se):
                print(f"    {label}: SE is NaN, skipping")
                return
            subgroups.append({'Subgroup': label, 'N': len(sub2),
                              'coef': coef, 'se': se,
                              'ci_lo': coef - 1.96*se, 'ci_hi': coef + 1.96*se})
            print(f"    {label}: h5104 coef={coef:.3f} ({se:.3f})")
        except Exception as e:
            print(f"    {label}: fit failed — {e}")

    fit_subgroup("Full Sample",           df.index.isin(df.index))
    fit_subgroup("Urban (rural=0)",       df['rural'] == 0)
    fit_subgroup("Rural (rural=1)",       df['rural'] == 1)
    fit_subgroup("Low Income (Q1+Q2)",    df['income_q'].isin([1, 2]))
    fit_subgroup("High Income (Q4+Q5)",   df['income_q'].isin([4, 5]))
    for r_val in [1, 2, 3, 4]:
        fit_subgroup(f"Region {r_val}",   df['region'] == r_val)

    if subgroups:
        df_sg = pd.DataFrame(subgroups)
        fig, ax = plt.subplots(figsize=(8, max(5, len(df_sg) * 0.5 + 1)))
        y_pos = range(len(df_sg))
        ax.scatter(df_sg['coef'], y_pos, color=COLORS[0], zorder=5, s=60)
        ax.errorbar(df_sg['coef'], y_pos,
                    xerr=np.array([df_sg['coef'] - df_sg['ci_lo'],
                                   df_sg['ci_hi'] - df_sg['coef']]),
                    fmt='none', color=COLORS[0], capsize=4, linewidth=1.5)
        ax.axvline(0, color='grey', linestyle='--', linewidth=1)
        ax.set_yticks(list(y_pos))
        ax.set_yticklabels([f"{r['Subgroup']} (N={r['N']:,})" for _, r in df_sg.iterrows()],
                           fontsize=9)
        ax.set_xlabel("h5104 Coefficient (95% CI)")
        ax.set_title("Figure 2B-2: Heterogeneity of h5104 Effect on h5105\n(Ordered Logit, Model C subgroups)")
        ax.xaxis.grid(True, linestyle='--', alpha=0.5)
        ax.set_axisbelow(True)
        plt.tight_layout()
        fig.savefig(f"{OUT}/fig_2b2_heterogeneity_coefplot.png", dpi=300, bbox_inches='tight')
        plt.close(fig)
        print(f"  Saved: fig_2b2_heterogeneity_coefplot.png")

    return ol_results


ol_results = section_2b2()


# ══════════════════════════════════════════════════════════════════════════════
# Section 2B-3: XGBoost
# ══════════════════════════════════════════════════════════════════════════════
print("\n── Section 2B-3: XGBoost ──")

def section_2b3():
    from xgboost import XGBClassifier
    from sklearn.model_selection import train_test_split, GridSearchCV
    from sklearn.metrics import accuracy_score, f1_score, cohen_kappa_score

    targets = ['h5103', 'h5104', 'h5105']
    metrics_rows = []
    feature_importances = {}

    param_grid = {
        'n_estimators':  [100, 200],
        'max_depth':     [3, 5],
        'learning_rate': [0.05, 0.1],
    }

    for target in targets:
        feat = CONTROLS.copy()
        if target == 'h5105':
            feat = CONTROLS + ['h5104']

        cols = [target] + feat
        sub  = df[cols].dropna()
        sub  = sub[sub[target].isin([1,2,3,4,5])]
        if target == 'h5105':
            sub = sub[sub['h5104'].isin([1,2,3,4,5])]

        print(f"  {target}: N = {len(sub):,}")

        y_raw = sub[target].astype(int)
        X     = sub[feat]
        # 0-index labels
        y_min = y_raw.min()
        y     = (y_raw - y_min).values
        X_vals = X.values

        X_train, X_test, y_train, y_test = train_test_split(
            X_vals, y, test_size=0.3, random_state=42
        )

        n_classes = len(np.unique(y))
        base_clf = XGBClassifier(
            objective='multi:softprob',
            num_class=n_classes,
            eval_metric='mlogloss',
            use_label_encoder=False,
            verbosity=0,
            random_state=42,
        )
        gs = GridSearchCV(base_clf, param_grid, cv=3, scoring='accuracy',
                          n_jobs=1, verbose=0)
        gs.fit(X_train, y_train)
        best = gs.best_estimator_
        print(f"    Best params: {gs.best_params_}")

        y_pred = best.predict(X_test)

        acc   = accuracy_score(y_test, y_pred)
        f1    = f1_score(y_test, y_pred, average='macro', zero_division=0)
        kappa = cohen_kappa_score(y_test, y_pred, weights='quadratic')

        # JSD: predicted-label distribution vs true-label distribution
        all_classes = np.arange(n_classes)
        true_dist   = np.array([(y_test == c).mean() for c in all_classes])
        pred_dist   = np.array([(y_pred == c).mean() for c in all_classes])
        # Avoid zeros for JSD
        eps = 1e-10
        true_dist = np.maximum(true_dist, eps); true_dist /= true_dist.sum()
        pred_dist = np.maximum(pred_dist, eps); pred_dist /= pred_dist.sum()
        jsd = jensenshannon(true_dist, pred_dist) ** 2  # squared = divergence

        metrics_rows.append({
            'Target': target, 'N_train': len(X_train), 'N_test': len(X_test),
            'Accuracy': round(acc, 4), 'Macro_F1': round(f1, 4),
            'Kappa_quadratic': round(kappa, 4), 'JSD': round(jsd, 6),
        })
        print(f"    Acc={acc:.4f}, F1={f1:.4f}, Kappa={kappa:.4f}, JSD={jsd:.6f}")

        # Feature importances
        fi = pd.Series(best.feature_importances_, index=feat).sort_values(ascending=False)
        feature_importances[target] = fi

    # Save metrics
    df_met = pd.DataFrame(metrics_rows)
    df_met.to_csv(f"{OUT}/table_2b3_xgboost_metrics.csv", index=False)
    print(f"  Saved: table_2b3_xgboost_metrics.csv")

    # Feature importance figure
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, target in zip(axes, targets):
        fi = feature_importances[target].head(15)
        y_pos = range(len(fi))
        ax.barh(list(y_pos), fi.values, color=COLORS[0], edgecolor='white')
        ax.set_yticks(list(y_pos))
        ax.set_yticklabels([v.replace('_', ' ') for v in fi.index], fontsize=8)
        ax.invert_yaxis()
        ax.set_title(f"Target: {target}", fontsize=11)
        ax.set_xlabel("Feature Importance (gain)")
        ax.xaxis.grid(True, linestyle='--', alpha=0.5)
        ax.set_axisbelow(True)

    fig.suptitle("Figure 2B-3: XGBoost Feature Importance (Top 15)",
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    fig.savefig(f"{OUT}/fig_2b3_feature_importance.png", dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: fig_2b3_feature_importance.png")

    return df_met, feature_importances


df_xgb_metrics, feature_importances = section_2b3()


# ══════════════════════════════════════════════════════════════════════════════
# Section 2B-4: Comparison Table (B1 vs B2)
# ══════════════════════════════════════════════════════════════════════════════
print("\n── Section 2B-4: Baseline Comparison Table ──")

def section_2b4():
    from statsmodels.miscmodels.ordinal_model import OrderedModel
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score, cohen_kappa_score

    # Both B1 and B2 use the same 70/30 holdout (random_state=42) for fair comparison.
    targets = ['h5103', 'h5104', 'h5105']
    rows = []

    for target in targets:
        feat = CONTROLS.copy()
        if target == 'h5105':
            feat = CONTROLS + ['h5104']

        cols = [target] + feat
        sub  = df[cols].dropna()
        sub  = sub[sub[target].isin([1,2,3,4,5])]
        if target == 'h5105':
            sub = sub[sub['h5104'].isin([1,2,3,4,5])]

        y_all = sub[target].astype(int)
        X_all = sub[feat]

        # Same 70/30 holdout split as XGBoost (random_state=42)
        idx = np.arange(len(sub))
        idx_train, idx_test = train_test_split(idx, test_size=0.3, random_state=42)

        y_train = y_all.iloc[idx_train]
        X_train = X_all.iloc[idx_train]
        y_test  = y_all.iloc[idx_test]
        X_test  = X_all.iloc[idx_test]

        print(f"  B1 {target}: train N={len(y_train):,}, test N={len(y_test):,}")

        # ── B1: Ordered Logit — fit on train, predict on test ─────────────────
        try:
            model  = OrderedModel(y_train, X_train, distr='logit')
            result = model.fit(method='bfgs', disp=False, maxiter=500)

            # Predict on holdout test set
            pred_probs = result.predict(exog=X_test)   # shape (N_test, n_categories)
            pred_idx   = np.argmax(pred_probs, axis=1)
            categories = np.sort(y_train.unique())
            pred_labels = categories[pred_idx]
            true_labels = y_test.values

            b1_acc   = accuracy_score(true_labels, pred_labels)
            b1_kappa = cohen_kappa_score(true_labels, pred_labels, weights='quadratic')

            all_classes = np.sort(np.unique(true_labels))
            eps = 1e-10
            true_dist = np.array([(true_labels == c).mean() for c in all_classes])
            pred_dist = np.array([(pred_labels == c).mean() for c in all_classes])
            true_dist = np.maximum(true_dist, eps); true_dist /= true_dist.sum()
            pred_dist = np.maximum(pred_dist, eps); pred_dist /= pred_dist.sum()
            b1_jsd = jensenshannon(true_dist, pred_dist) ** 2

            print(f"    B1 holdout: Acc={b1_acc:.4f}, Kappa={b1_kappa:.4f}, JSD={b1_jsd:.6f}")
        except Exception as e:
            print(f"    B1 {target}: failed — {e}")
            b1_acc = b1_kappa = b1_jsd = np.nan

        # ── B2: XGBoost from table (already on holdout test set) ──────────────
        xgb_row = df_xgb_metrics[df_xgb_metrics['Target'] == target]
        if len(xgb_row):
            r = xgb_row.iloc[0]
            b2_acc   = r['Accuracy']
            b2_kappa = r['Kappa_quadratic']
            b2_jsd   = r['JSD']
        else:
            b2_acc = b2_kappa = b2_jsd = np.nan

        rows.append({
            'Target':      target,
            'N_test':      len(y_test),
            'B1_accuracy': round(b1_acc, 4) if not np.isnan(b1_acc) else np.nan,
            'B1_kappa':    round(b1_kappa, 4) if not np.isnan(b1_kappa) else np.nan,
            'B1_JSD':      round(b1_jsd, 6) if not np.isnan(b1_jsd) else np.nan,
            'B2_accuracy': b2_acc,
            'B2_kappa':    b2_kappa,
            'B2_JSD':      b2_jsd,
        })

    df_comp = pd.DataFrame(rows)
    df_comp.to_csv(f"{OUT}/table_2b4_baseline_comparison.csv", index=False)
    print(f"  Saved: table_2b4_baseline_comparison.csv")
    print(df_comp.to_string(index=False))

    # LaTeX
    tex_lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Table 2B-4: Baseline Model Comparison (B1: Ordered Logit vs.\ B2: XGBoost)}",
        r"\label{tab:baseline_comparison}",
        r"\small",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"& \multicolumn{3}{c}{B1: Ordered Logit} & \multicolumn{3}{c}{B2: XGBoost} \\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
        r"Target & Accuracy & $\kappa$ & JSD & Accuracy & $\kappa$ & JSD \\",
        r"\midrule",
    ]
    for _, row in df_comp.iterrows():
        tex_lines.append(
            f"{row['Target']} & {row['B1_accuracy']} & {row['B1_kappa']} & {row['B1_JSD']} & "
            f"{row['B2_accuracy']} & {row['B2_kappa']} & {row['B2_JSD']} \\\\"
        )
    tex_lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\begin{tablenotes}",
        r"\small",
        r"\item \textit{Notes:} Both B1 and B2 evaluated on the same 30\% holdout (random\_state=42). "
        r"B1 = Ordered Logit, argmax of predicted probabilities on test set. "
        r"B2 = XGBoost best model from GridSearchCV. "
        r"$\kappa$ = quadratic-weighted Cohen's Kappa. JSD = Jensen--Shannon divergence (class distributions).",
        r"\end{tablenotes}",
        r"\end{table}",
    ]
    with open(f"{OUT}/table_2b4_baseline_comparison.tex", 'w') as f:
        f.write('\n'.join(tex_lines) + '\n')
    print(f"  Saved: table_2b4_baseline_comparison.tex")


section_2b4()


# ══════════════════════════════════════════════════════════════════════════════
# Summary
# ══════════════════════════════════════════════════════════════════════════════
print("\n✓ All Step 2B outputs saved to:", OUT)
import glob
files = sorted(glob.glob(f"{OUT}/*"))
for fp in files:
    size = os.path.getsize(fp)
    print(f"  {os.path.basename(fp):55s} {size/1024:.1f} KB")
