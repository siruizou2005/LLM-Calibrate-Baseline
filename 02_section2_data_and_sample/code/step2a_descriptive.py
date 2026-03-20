"""
Step 2A: Descriptive Statistics Analysis
CHFS Panel Data - Publication-ready figures and tables
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from scipy import stats
import os
import warnings
warnings.filterwarnings('ignore')

# ── Setup ──────────────────────────────────────────────────────────────────────
BASE = "/Users/zousirui/Desktop/LLM-Calibrate"
OUT  = f"{BASE}/outputs/2A"
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'axes.titlesize': 11,
    'axes.labelsize': 10,
    'xtick.labelsize': 8,
    'ytick.labelsize': 9,
    'legend.fontsize': 9,
})

# Load data
df_full  = pd.read_csv(f"{BASE}/Data-panel/master_panel.csv")
df_track = pd.read_csv(f"{BASE}/Data-panel/master_panel_tracking.csv")
print(f"Full sample:     {len(df_full):,} rows")
print(f"Tracking sample: {len(df_track):,} rows")

COLORS = plt.cm.tab10.colors


# ══════════════════════════════════════════════════════════════════════════════
# Figure 2A-1: Outcome Variable Distributions
# ══════════════════════════════════════════════════════════════════════════════
def fig_outcome_distributions():
    vars_info = [
        ("h5103",    "Income vs Expenses\n(2019)",
         {1:"Far above\nexpenses", 2:"Slight\nsurplus", 3:"Balanced",
          4:"Slight\ndeficit", 5:"Far below\nexpenses"}),
        ("h5104",    "Consumption vs Last Year\n(2019)",
         {1:"Much\nmore", 2:"Slightly\nmore", 3:"About\nsame",
          4:"Slightly\nless", 5:"Much\nless"}),
        ("h5105",    "Expected Consumption\nNext Year (2019)",
         {1:"Much\nmore", 2:"Slightly\nmore", 3:"About\nsame",
          4:"Slightly\nless", 5:"Much\nless"}),
        ("h3104",    "Risk Preference\n(2019)",
         {1:"High risk\nhigh return", 2:"Slightly\nhigher risk",
          3:"Average\nrisk", 4:"Slightly\nlower risk",
          5:"Low risk", 6:"No\ninvestment"}),
        ("h3104_17", "Risk Preference\n(2017)",
         {1:"High risk\nhigh return", 2:"Slightly\nhigher risk",
          3:"Average\nrisk", 4:"Slightly\nlower risk",
          5:"Low risk", 6:"No\ninvestment"}),
        ("risk_15",  "Risk Preference\n(2015)",
         {1:"High risk\nhigh return", 2:"Slightly\nhigher risk",
          3:"Average\nrisk", 4:"Slightly\nlower risk",
          5:"Low risk", 6:"No\ninvestment"}),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    axes = axes.flatten()

    for ax, (var, title, label_map) in zip(axes, vars_info):
        s = df_full[var].dropna()
        s = s[s.isin(label_map.keys())]
        counts = s.value_counts(normalize=True).sort_index() * 100

        keys   = list(label_map.keys())
        labels = [label_map[k] for k in keys]
        vals   = [counts.get(k, 0) for k in keys]

        bars = ax.bar(range(len(keys)), vals,
                      color=[COLORS[i % 10] for i in range(len(keys))],
                      edgecolor='white', linewidth=0.5)

        for bar, pct in zip(bars, vals):
            if pct > 0:
                ax.annotate(f"{pct:.1f}%",
                            xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                            xytext=(0, 3), textcoords="offset points",
                            ha='center', va='bottom', fontsize=7.5)

        ax.set_xticks(range(len(keys)))
        ax.set_xticklabels(labels, fontsize=7.5)
        ax.set_title(title, pad=8)
        ax.set_ylabel("Percentage (%)")
        ax.set_ylim(0, max(vals) * 1.15 if vals else 1)
        n_valid = len(s)
        ax.text(0.98, 0.97, f"N={n_valid:,}", transform=ax.transAxes,
                ha='right', va='top', fontsize=8, color='grey')
        ax.yaxis.grid(True, linestyle='--', alpha=0.5)
        ax.set_axisbelow(True)

    fig.suptitle("Figure 2A-1: Outcome Variable Distributions (CHFS Full Sample)",
                 fontsize=13, fontweight='bold', y=1.01)
    plt.tight_layout()
    path = f"{OUT}/fig_2a1_outcome_distributions.png"
    fig.savefig(path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved: {path}")


# ══════════════════════════════════════════════════════════════════════════════
# Figures 2A-2: Consumption Structure
# ══════════════════════════════════════════════════════════════════════════════
def fig_consumption_structure():
    df = df_full.copy()
    df = df[(df['total_consump_19'] > 0) & (df['total_income_19'] > 0)].copy()

    # Quintile of income
    df['quintile'] = pd.qcut(df['total_income_19'], 5, labels=['Q1','Q2','Q3','Q4','Q5'])

    # Engel coefficient
    df['engel'] = df['food_con'] / df['total_consump_19'] * 100

    # ── Engel plot ────────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(7, 5))
    for rural_val, label, color, marker in [
        (0, 'Urban', COLORS[0], 'o'),
        (1, 'Rural', COLORS[3], 's'),
    ]:
        grp = df[df['rural'] == rural_val].groupby('quintile', observed=True)['engel'].mean()
        ax.plot(grp.index, grp.values, marker=marker, color=color,
                label=label, linewidth=2, markersize=7)
        for q, v in zip(grp.index, grp.values):
            ax.annotate(f"{v:.1f}%", (q, v), textcoords="offset points",
                        xytext=(0, 7), ha='center', fontsize=8)

    ax.set_xlabel("Income Quintile")
    ax.set_ylabel("Engel Coefficient (Food / Total Consumption, %)")
    ax.set_title("Figure 2A-2a: Engel Coefficient by Income Quintile and Residence")
    ax.legend()
    ax.yaxis.grid(True, linestyle='--', alpha=0.5)
    ax.set_axisbelow(True)
    plt.tight_layout()
    path = f"{OUT}/fig_2a2_engel.png"
    fig.savefig(path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved: {path}")

    # ── Stacked bar ──────────────────────────────────────────────────────────
    con_cols = ['food_con', 'resident_con', 'travel_con', 'educ_con', 'medical_con']
    df['other_con'] = (df['total_consump_19'] - df[con_cols].sum(axis=1)).clip(lower=0)
    all_cols  = con_cols + ['other_con']
    col_labels = ['Food', 'Housing', 'Transport', 'Education', 'Medical', 'Other']

    # Shares by quintile
    grp = df.groupby('quintile', observed=True)
    shares = grp[all_cols].mean()
    totals = shares.sum(axis=1)
    pct = shares.div(totals, axis=0) * 100

    fig, ax = plt.subplots(figsize=(8, 5))
    bottom = np.zeros(len(pct))
    for i, (col, label) in enumerate(zip(all_cols, col_labels)):
        vals = pct[col].values
        bars = ax.bar(pct.index, vals, bottom=bottom,
                      color=COLORS[i % 10], label=label, edgecolor='white', linewidth=0.4)
        # Annotate if share >= 5%
        for j, (bar, v, b) in enumerate(zip(bars, vals, bottom)):
            if v >= 5:
                ax.text(bar.get_x() + bar.get_width() / 2, b + v / 2,
                        f"{v:.1f}%", ha='center', va='center', fontsize=7.5,
                        color='white', fontweight='bold')
        bottom += vals

    ax.set_xlabel("Income Quintile")
    ax.set_ylabel("Share of Total Consumption (%)")
    ax.set_title("Figure 2A-2b: Consumption Structure by Income Quintile (2019)")
    ax.legend(loc='upper right', bbox_to_anchor=(1.15, 1))
    ax.set_ylim(0, 105)
    ax.yaxis.grid(False)
    plt.tight_layout()
    path = f"{OUT}/fig_2a2_consumption_structure.png"
    fig.savefig(path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved: {path}")


# ══════════════════════════════════════════════════════════════════════════════
# Table 2A-3: Summary Statistics
# ══════════════════════════════════════════════════════════════════════════════
def table_summary_stats():
    rows = []

    def fmt_mean_sd(s):
        s = pd.to_numeric(s, errors='coerce').dropna()
        if len(s) == 0:
            return "—", "—"
        return f"{s.mean():.2f}", f"{s.std():.2f}"

    def add_continuous(var, label, fmt=None):
        s_full  = df_full[var].dropna()  if var in df_full.columns  else pd.Series(dtype=float)
        s_track = df_track[var].dropna() if var in df_track.columns else pd.Series(dtype=float)
        s_full  = pd.to_numeric(s_full,  errors='coerce').dropna()
        s_track = pd.to_numeric(s_track, errors='coerce').dropna()
        m_f, sd_f = (f"{s_full.mean():.2f}",  f"{s_full.std():.2f}")  if len(s_full)  else ("—","—")
        m_t, sd_t = (f"{s_track.mean():.2f}", f"{s_track.std():.2f}") if len(s_track) else ("—","—")
        if len(s_full) > 0 and len(s_track) > 0:
            _, pval = stats.ttest_ind(s_full, s_track, equal_var=False)
            pval_str = f"{pval:.3f}"
        else:
            pval_str = "—"
        rows.append({
            'Variable': label, 'Type': 'continuous',
            'Full_mean': m_f, 'Full_sd': sd_f,
            'Track_mean': m_t, 'Track_sd': sd_t,
            'p_value': pval_str
        })

    def add_binary(var, label, true_val=1):
        def pct(df_, v):
            if v not in df_.columns: return "—", 0
            s = df_[v].dropna()
            if len(s) == 0: return "—", 0
            p = (s == true_val).mean() * 100
            return f"{p:.1f}\\%", p
        pf, nf = pct(df_full,  var)
        pt, nt = pct(df_track, var)
        # chi2 — use .values to avoid index misalignment from overlapping integer indices
        try:
            sf = df_full[var].dropna()  if var in df_full.columns  else pd.Series(dtype=float)
            st = df_track[var].dropna() if var in df_track.columns else pd.Series(dtype=float)
            group_arr = np.array(['full'] * len(sf) + ['track'] * len(st))
            vals_arr  = np.concatenate([sf.values, st.values])
            ct = pd.crosstab(group_arr, vals_arr)
            _, pval, _, _ = stats.chi2_contingency(ct)
            pval_str = f"{pval:.3f}"
        except Exception:
            pval_str = "—"
        rows.append({
            'Variable': label, 'Type': 'binary',
            'Full_mean': pf, 'Full_sd': '',
            'Track_mean': pt, 'Track_sd': '',
            'p_value': pval_str
        })

    def add_categorical(var, label, level_labels=None):
        # Header row
        rows.append({'Variable': label, 'Type': 'categorical_header',
                     'Full_mean': '', 'Full_sd': '', 'Track_mean': '', 'Track_sd': '', 'p_value': ''})
        sf = df_full[var].dropna()  if var in df_full.columns  else pd.Series(dtype=float)
        st = df_track[var].dropna() if var in df_track.columns else pd.Series(dtype=float)
        levels = sorted(set(sf.unique()) | set(st.unique()))
        for lv in levels:
            lv_label = level_labels.get(lv, str(lv)) if level_labels else str(lv)
            pf = (sf == lv).mean() * 100 if len(sf) else 0
            pt = (st == lv).mean() * 100 if len(st) else 0
            rows.append({
                'Variable': f"  {lv_label}", 'Type': 'categorical_level',
                'Full_mean': f"{pf:.1f}\\%", 'Full_sd': '',
                'Track_mean': f"{pt:.1f}\\%", 'Track_sd': '',
                'p_value': ''
            })
        # Chi2 p-value on header row
        try:
            sf_arr = sf.astype(str).values
            st_arr = st.astype(str).values
            combined = np.concatenate([sf_arr, st_arr])
            groups   = np.array(['full'] * len(sf_arr) + ['track'] * len(st_arr))
            ct = pd.crosstab(groups, combined)
            _, pval, _, _ = stats.chi2_contingency(ct)
            rows[-len(levels) - 1]['p_value'] = f"{pval:.3f}"
        except Exception:
            pass

    # ── Add variables ─────────────────────────────────────────────────────────
    add_continuous('age_19',           'Age (years)')
    add_binary('sex_19',               'Male (%)', true_val=1)
    add_categorical('edu_19',          'Education',
                    {1:'No schooling', 2:'Primary school', 3:'Middle school',
                     4:'High school',  5:'Vocational school',
                     6:'Junior college', 7:'University', 8:"Master's", 9:'PhD'})
    add_binary('rural',                'Rural (%)', true_val=1)
    add_categorical('region',          'Region',
                    {1:'East', 2:'Central', 3:'West', 4:'Northeast'})
    add_continuous('total_income_19',  'Annual household income (CNY)')
    add_continuous('total_asset_19',   'Total household assets (CNY)')
    add_continuous('total_consump_19', 'Annual household consumption (CNY)')
    add_continuous('total_debt_19',    'Total household debt (CNY)')
    add_continuous('h5103',            'Income vs Expenses (h5103)')
    add_continuous('h5104',            'Consumption vs Last Year (h5104)')
    add_continuous('h5105',            'Expected Consumption Next Year (h5105)')
    add_continuous('h3104',            'Risk Preference 2019 (h3104)')

    # Observation counts
    n_full  = len(df_full)
    n_track = len(df_track)

    df_tbl = pd.DataFrame(rows)

    # ── CSV ──────────────────────────────────────────────────────────────────
    csv_path = f"{OUT}/table_2a3_summary_stats.csv"
    df_tbl.to_csv(csv_path, index=False)
    print(f"Saved: {csv_path}")

    # ── LaTeX ─────────────────────────────────────────────────────────────────
    tex_lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Table 2A-3: Summary Statistics --- Full Sample vs.\ Tracking Sample}",
        r"\label{tab:summary_stats}",
        r"\small",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"& \multicolumn{2}{c}{Full Sample} & \multicolumn{2}{c}{Tracking Sample} & \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
        r"Variable & Mean & SD & Mean & SD & $p$-value \\",
        r"\midrule",
        rf"Observations & \multicolumn{{2}}{{c}}{{{n_full:,}}} & \multicolumn{{2}}{{c}}{{{n_track:,}}} & \\",
        r"\midrule",
    ]

    for _, row in df_tbl.iterrows():
        var_esc = row['Variable'].replace('_', r'\_').replace('%', r'\%')
        rtype   = row['Type']
        if rtype == 'continuous':
            line = (f"{var_esc} & {row['Full_mean']} & {row['Full_sd']} & "
                    f"{row['Track_mean']} & {row['Track_sd']} & {row['p_value']} \\\\")
        elif rtype == 'binary':
            fval = row['Full_mean']   # already has \%
            tval = row['Track_mean']
            pval = row['p_value']
            line = f"{var_esc} & \\multicolumn{{2}}{{c}}{{{fval}}} & \\multicolumn{{2}}{{c}}{{{tval}}} & {pval} \\\\"
        elif rtype == 'categorical_header':
            line = f"\\textit{{{var_esc}}} & & & & & {row['p_value']} \\\\"
        elif rtype == 'categorical_level':
            fval = row['Full_mean']
            tval = row['Track_mean']
            line = f"{var_esc} & \\multicolumn{{2}}{{c}}{{{fval}}} & \\multicolumn{{2}}{{c}}{{{tval}}} & \\\\"
        else:
            continue
        tex_lines.append(line)

    tex_lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\begin{tablenotes}",
        r"\small",
        r"\item \textit{Notes:} Continuous variables reported as mean (SD). "
        r"Binary variables reported as percentage. "
        r"$p$-values from two-sample $t$-tests (continuous) or $\chi^2$ tests (categorical/binary).",
        r"\end{tablenotes}",
        r"\end{table}",
    ]

    tex_path = f"{OUT}/table_2a3_summary_stats.tex"
    with open(tex_path, 'w') as f:
        f.write('\n'.join(tex_lines) + '\n')
    print(f"Saved: {tex_path}")


# ══════════════════════════════════════════════════════════════════════════════
# Figure 2A-4: h3104 Heterogeneity
# ══════════════════════════════════════════════════════════════════════════════
def fig_h3104_heterogeneity():
    RISK_VALS   = [1, 2, 3, 4, 5, 6]
    RISK_LABELS = ["High\nrisk", "Slight\nhigh", "Average", "Slight\nlow", "Low\nrisk", "No\ninvest"]

    def group_pct(series, vals=RISK_VALS):
        s = series.dropna()
        s = s[s.isin(vals)]
        if len(s) == 0:
            return [0.0] * len(vals)
        vc = s.value_counts(normalize=True) * 100
        return [vc.get(v, 0.0) for v in vals]

    # Income quintile on full sample
    df_q = df_full.copy()
    mask = (df_q['total_consump_19'] > 0) & (df_q['total_income_19'] > 0)
    df_q = df_q[mask].copy()
    df_q['quintile_num'] = pd.qcut(df_q['total_income_19'], 5, labels=False) + 1

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # ── Top-left: Full sample h3104 ───────────────────────────────────────────
    ax = axes[0, 0]
    pcts = group_pct(df_full['h3104'])
    bars = ax.bar(range(len(RISK_VALS)), pcts,
                  color=[COLORS[i % 10] for i in range(len(RISK_VALS))],
                  edgecolor='white')
    for bar, p in zip(bars, pcts):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                f"{p:.1f}%", ha='center', va='bottom', fontsize=8)
    ax.set_xticks(range(len(RISK_VALS)))
    ax.set_xticklabels(RISK_LABELS)
    ax.set_title("(A) Full Sample Risk Preference Distribution (2019)")
    ax.set_ylabel("Percentage (%)")
    n = df_full['h3104'].dropna().shape[0]
    ax.text(0.98, 0.97, f"N={n:,}", transform=ax.transAxes,
            ha='right', va='top', fontsize=8, color='grey')
    ax.yaxis.grid(True, linestyle='--', alpha=0.5); ax.set_axisbelow(True)

    # ── Top-right: Urban vs Rural ─────────────────────────────────────────────
    ax = axes[0, 1]
    groups = [(0, 'Urban', COLORS[0]), (1, 'Rural', COLORS[3])]
    width  = 0.35
    x      = np.arange(len(RISK_VALS))
    offsets = [-width/2, width/2]
    for (rv, label, color), offset in zip(groups, offsets):
        pcts = group_pct(df_full.loc[df_full['rural'] == rv, 'h3104'])
        bars = ax.bar(x + offset, pcts, width, label=label, color=color,
                      edgecolor='white', alpha=0.85)
        for bar, p in zip(bars, pcts):
            if p > 1:
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                        f"{p:.1f}", ha='center', va='bottom', fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels(RISK_LABELS)
    ax.set_title("(B) Risk Preference by Urban/Rural (2019)")
    ax.set_ylabel("Percentage (%)")
    ax.legend()
    ax.yaxis.grid(True, linestyle='--', alpha=0.5); ax.set_axisbelow(True)

    # ── Bottom-left: Low vs High income ──────────────────────────────────────
    ax = axes[1, 0]
    low_mask  = df_q['quintile_num'].isin([1, 2])
    high_mask = df_q['quintile_num'].isin([4, 5])
    groups_inc = [
        (low_mask,  'Low Income\n(Q1+Q2)', COLORS[2]),
        (high_mask, 'High Income\n(Q4+Q5)', COLORS[1]),
    ]
    offsets = [-width/2, width/2]
    for (mask_, label, color), offset in zip(groups_inc, offsets):
        pcts = group_pct(df_q.loc[mask_, 'h3104'])
        bars = ax.bar(x + offset, pcts, width, label=label, color=color,
                      edgecolor='white', alpha=0.85)
        for bar, p in zip(bars, pcts):
            if p > 1:
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                        f"{p:.1f}", ha='center', va='bottom', fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels(RISK_LABELS)
    ax.set_title("(C) Risk Preference by Income Group (Q3 excluded)")
    ax.set_ylabel("Percentage (%)")
    ax.legend()
    ax.yaxis.grid(True, linestyle='--', alpha=0.5); ax.set_axisbelow(True)

    # ── Bottom-right: Three waves (tracking sample) ───────────────────────────
    ax = axes[1, 1]
    waves = [
        ('h3104',    '2019', COLORS[0]),
        ('h3104_17', '2017', COLORS[1]),
        ('risk_15',  '2015', COLORS[2]),
    ]
    n_waves = len(waves)
    width_w = 0.25
    offsets_w = [(i - 1) * width_w for i in range(n_waves)]
    for (var, yr, color), offset in zip(waves, offsets_w):
        pcts = group_pct(df_track[var] if var in df_track.columns else pd.Series(dtype=float))
        bars = ax.bar(x + offset, pcts, width_w, label=yr, color=color,
                      edgecolor='white', alpha=0.85)
        for bar, p in zip(bars, pcts):
            if p > 2:
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                        f"{p:.1f}", ha='center', va='bottom', fontsize=6.5)
    ax.set_xticks(x)
    ax.set_xticklabels(RISK_LABELS)
    ax.set_title("(D) Risk Preference Across Waves — Tracking Sample")
    ax.set_ylabel("Percentage (%)")
    ax.legend(title='Wave')
    ax.yaxis.grid(True, linestyle='--', alpha=0.5); ax.set_axisbelow(True)

    fig.suptitle("Figure 2A-4: Risk Preference Heterogeneity (h3104)",
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    path = f"{OUT}/fig_2a4_h3104_heterogeneity.png"
    fig.savefig(path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved: {path}")


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════
if __name__ == '__main__':
    print("\n── Figure 2A-1: Outcome Distributions ──")
    fig_outcome_distributions()

    print("\n── Figures 2A-2: Consumption Structure ──")
    fig_consumption_structure()

    print("\n── Table 2A-3: Summary Statistics ──")
    table_summary_stats()

    print("\n── Figure 2A-4: h3104 Heterogeneity ──")
    fig_h3104_heterogeneity()

    print("\n✓ All outputs saved to:", OUT)
    import glob
    files = sorted(glob.glob(f"{OUT}/*"))
    for f in files:
        size = os.path.getsize(f)
        print(f"  {os.path.basename(f):55s} {size/1024:.1f} KB")
