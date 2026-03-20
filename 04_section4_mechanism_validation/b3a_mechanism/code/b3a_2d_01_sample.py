"""
2D B3a Step 1: Sample from 5 groups (4 shock types + control) + distribution check

Outputs:
  outputs/2D/LLM/b3a_2d_sample.csv        -- sampled data (with shock_group label)
  outputs/2D/LLM/table_b3a_2d_sampling.csv -- distribution comparison across groups
  outputs/2D/LLM/fig_b3a_2d_sampling.png   -- distribution comparison figure
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.stats import chi2_contingency, ks_2samp, chisquare
import os, warnings
warnings.filterwarnings("ignore")

BASE = "/Users/zousirui/Desktop/LLM-Calibrate"
OUT  = f"{BASE}/outputs/2D/LLM"
os.makedirs(OUT, exist_ok=True)

RANDOM_STATE = 42
N_DISASTER   = 60
N_MANMADE    = None   # take all
N_ILLNESS    = 60
N_ECON       = None   # take all
N_CONTROL    = 100

REQUIRED = ['h5103','h5104','h5105',
            'age_17','sex_17','edu_17','rural_17','region','prov','city_level',
            'total_income_17','total_asset_17','total_consump_17',
            'h3104','total_consump_19',
            'food_con','resident_con','travel_con','educ_con','medical_con']

plt.rcParams.update({"font.family":"DejaVu Sans","axes.titlesize":9,
                     "axes.labelsize":8,"xtick.labelsize":7,"ytick.labelsize":7})

# -- 1. Load data and identify shocks ----------------------------------------
print("Loading data...")
df = pd.read_csv(f"{BASE}/Data-panel/master_panel_tracking.csv")
print(f"  Tracking panel: {len(df):,} households")

for i in [1,2,3,4]:
    df[f'treat_{i}'] = ((df[f'h3117_{i}_mc']==1) &
                         (df[f'h3117_exinteger{i}']>2017)).astype(int)
df['treat_windfall'] = ((df['h3117_5_mc']==1) &
                         (df['h3117_exinteger5']>2017)).astype(int)
df['n_neg'] = df[['treat_1','treat_2','treat_3','treat_4']].sum(axis=1)
df['strict_ctrl'] = ((df['n_neg']==0) & (df['treat_windfall']==0)).astype(int)

# Fill missing values
df['total_debt_17'] = df['total_debt_17'].fillna(0)
df['h3101']         = df['h3101'].fillna(df['h3101'].median())

# -- 2. Filter each group and sample -----------------------------------------
GROUPS = [
    (1, 'disaster', 'Natural disaster',        N_DISASTER),
    (2, 'manmade',  'Man-made shock',           N_MANMADE),
    (3, 'illness',  'Serious illness',          N_ILLNESS),
    (4, 'econ',     'Economic deterioration',   N_ECON),
]

frames = []
for shock_idx, shock_key, shock_label, n_sample in GROUPS:
    raw_pool = df[
        (df[f'treat_{shock_idx}']==1) &
        (df['n_neg']==1) &
        (df['treat_windfall']==0)
    ]
    pool = raw_pool.dropna(subset=REQUIRED).copy()
    valid_n = len(pool)

    pool['shock_group']  = shock_key
    pool['shock_label']  = shock_label
    pool['shock_year']   = pool[f'h3117_exinteger{shock_idx}'].astype('Int64')
    pool['is_treated']   = 1

    # Exclude shock_year=2019 (survey asks about "last year 2018"; 2019 shocks conflict)
    n_before = len(pool)
    pool = pool[pool['shock_year'] != 2019].copy()
    n_excluded = n_before - len(pool)
    eligible_n = len(pool)
    if n_excluded > 0:
        print(f"    Excluded {n_excluded} households with shock_year=2019")

    if n_sample and len(pool) > n_sample:
        pool = pool.sample(n=n_sample, random_state=RANDOM_STATE)
    print(f"  {shock_label}: pool={len(raw_pool)}, "
          f"valid after dropna={valid_n}, "
          f"eligible after year filter={eligible_n}, "
          f"sampled={len(pool)}")
    frames.append(pool)

# Control group
ctrl_pool = df[df['strict_ctrl']==1].dropna(subset=REQUIRED).copy()
ctrl_sample = ctrl_pool.sample(n=N_CONTROL, random_state=RANDOM_STATE)
ctrl_sample['shock_group'] = 'control'
ctrl_sample['shock_label'] = 'No event (control)'
ctrl_sample['shock_year']  = pd.NA
ctrl_sample['is_treated']  = 0
print(f"  Control: pool={len(ctrl_pool)}, sampled={len(ctrl_sample)}")
frames.append(ctrl_sample)

sample = pd.concat(frames, ignore_index=True).reset_index(drop=True)
sample.insert(0, "sample_index", sample.index.astype(int))
assert sample["sample_index"].is_unique, "sample_index must be unique"
treated_2019 = sample[(sample["shock_group"] != "control") & (sample["shock_year"] == 2019)]
assert len(treated_2019) == 0, "Task 1 sample must exclude treated households with shock_year=2019"
print(f"\nTotal sample: {len(sample)} households")
print(sample['shock_group'].value_counts().to_string())

sample.to_csv(f"{OUT}/b3a_2d_sample.csv", index=False)
print(f"\nSaved: outputs/2D/LLM/b3a_2d_sample.csv")

# -- 3. Distribution check (sample vs full tracking panel) --------------------
RURAL_LBL  = {0:"Urban", 1:"Rural"}
REGION_LBL = {1:"East", 2:"Central", 3:"West", 4:"Northeast"}
EDU_LBL    = {1:"No edu",2:"Primary",3:"Middle",4:"High school",
              5:"Junior col",6:"Bachelor",7:"Master",8:"PhD",9:"Other"}

def chi2_compare(full, samp, col):
    cats = sorted(full[col].dropna().unique())
    fp   = full[col].value_counts(normalize=True).reindex(cats, fill_value=0)
    sp   = samp[col].value_counts(normalize=True).reindex(cats, fill_value=0)
    sc   = samp[col].value_counts().reindex(cats, fill_value=0)
    from scipy.stats import chisquare
    _, p = chisquare(sc.values, f_exp=fp.values*len(samp))
    return round(p,4), fp.values, sp.values, cats

print("\n=== Distribution check (sample vs full tracking panel) ===")
check_cats = [('rural_17','City/Rural'),('region','Region'),('edu_17','Education')]
check_cont = [('age_17','Age'),('total_income_17','Income 2017')]
results = []

full_track = df.copy()
for col, name in check_cats:
    p, fp, sp, cats = chi2_compare(full_track, sample, col)
    flag = " WARNING" if p < 0.05 else ""
    print(f"  [{name}] chi2 p={p}{flag}")
    results.append({"dim":name,"test":"chi2","p":p,"warn":p<0.05})

for col, name in check_cont:
    fv = full_track[col].dropna().values
    sv = sample[col].dropna().values
    _, p = ks_2samp(fv, sv)
    flag = " WARNING" if p < 0.05 else ""
    print(f"  [{name}] KS p={round(p,4)}{flag}")
    results.append({"dim":name,"test":"KS","p":round(p,4),"warn":p<0.05})

pd.DataFrame(results).to_csv(f"{OUT}/table_b3a_2d_sampling.csv", index=False)
warn_n = sum(r['warn'] for r in results)
if warn_n == 0:
    print("  All p>=0.05, sampling representative.")
else:
    print(f"  {warn_n} dimension(s) p<0.05, record bias.")

# -- 4. Visualization --------------------------------------------------------
SHOCK_COLORS = {"disaster":"#E74C3C","manmade":"#E67E22",
                "illness":"#9B59B6","econ":"#2C3E50","control":"#27AE60"}

fig, axes = plt.subplots(2, 3, figsize=(14, 8))
fig.suptitle("2D B3a Sampling: Group Composition & Key Distributions", fontsize=11, y=1.01)

# (0,0) Group sizes
ax = axes[0,0]
grp = sample.groupby('shock_label').size().reset_index(name='n')
grp_order = ['No event (control)','Natural disaster','Man-made shock',
             'Serious illness','Economic deterioration']
grp = grp.set_index('shock_label').reindex(grp_order).reset_index()
colors = [SHOCK_COLORS[k] for k in ['control','disaster','manmade','illness','econ']]
ax.barh(grp['shock_label'], grp['n'], color=colors, alpha=0.85)
for i,(n,lbl) in enumerate(zip(grp['n'],grp['shock_label'])):
    ax.text(n+0.5, i, str(n), va='center', fontsize=8)
ax.set_xlabel("N households"); ax.set_title("Sample Size by Group")
ax.spines[['top','right']].set_visible(False)

# (0,1) Rural/urban by group
ax = axes[0,1]
rural_grp = sample.groupby(['shock_group','rural_17']).size().unstack(fill_value=0)
rural_pct  = rural_grp.div(rural_grp.sum(axis=1),axis=0)*100
order_keys = ['control','disaster','manmade','illness','econ']
rural_pct  = rural_pct.reindex(order_keys)
x = np.arange(len(rural_pct))
ax.bar(x, rural_pct.get(0,0), label='Urban', color='#4878CF', alpha=0.8)
ax.bar(x, rural_pct.get(1,0), bottom=rural_pct.get(0,0), label='Rural', color='#D65F5F', alpha=0.8)
ax.set_xticks(x); ax.set_xticklabels(['Ctrl','Disas','Manm','Ill','Econ'], fontsize=7)
ax.set_ylabel("Share (%)"); ax.set_title("Urban/Rural Composition")
ax.legend(fontsize=7); ax.spines[['top','right']].set_visible(False)

# (0,2) Region by group
ax = axes[0,2]
reg_grp = sample.groupby(['shock_group','region']).size().unstack(fill_value=0)
reg_pct  = reg_grp.div(reg_grp.sum(axis=1),axis=0)*100
reg_pct  = reg_pct.reindex(order_keys)
reg_colors = ['#4878CF','#6ACC65','#D65F5F','#EDC948']
bottom = np.zeros(len(reg_pct))
for ri, (rcol, rlbl) in enumerate([(1,'East'),(2,'Central'),(3,'West'),(4,'NE')]):
    vals = reg_pct.get(rcol, pd.Series(0, index=reg_pct.index)).values
    ax.bar(x, vals, bottom=bottom, color=reg_colors[ri], label=rlbl, alpha=0.85)
    bottom += vals
ax.set_xticks(x); ax.set_xticklabels(['Ctrl','Disas','Manm','Ill','Econ'], fontsize=7)
ax.set_ylabel("Share (%)"); ax.set_title("Region Composition")
ax.legend(fontsize=7, loc='upper right'); ax.spines[['top','right']].set_visible(False)

# (1,0) Age distribution
ax = axes[1,0]
for key in order_keys:
    sub = sample[sample['shock_group']==key]['age_17'].dropna()
    ax.hist(sub, bins=15, density=True, alpha=0.5, color=SHOCK_COLORS[key],
            label=key[:4])
ax.set_xlabel("Age (2017)"); ax.set_ylabel("Density")
ax.set_title("Age Distribution by Group")
ax.legend(fontsize=7); ax.spines[['top','right']].set_visible(False)

# (1,1) Log income distribution
ax = axes[1,1]
for key in order_keys:
    sub = np.log1p(sample[sample['shock_group']==key]['total_income_17'].dropna())
    ax.hist(sub, bins=15, density=True, alpha=0.5, color=SHOCK_COLORS[key],
            label=key[:4])
ax.set_xlabel("log(Income 2017 + 1)"); ax.set_ylabel("Density")
ax.set_title("Income Distribution by Group")
ax.legend(fontsize=7); ax.spines[['top','right']].set_visible(False)

# (1,2) H3104 risk preference by group
ax = axes[1,2]
risk_grp = sample.groupby(['shock_group','h3104']).size().unstack(fill_value=0)
risk_pct  = risk_grp.div(risk_grp.sum(axis=1),axis=0)*100
risk_pct  = risk_pct.reindex(order_keys)
rcolors = ['#E74C3C','#E67E22','#F1C40F','#2ECC71','#3498DB','#9B59B6']
bottom = np.zeros(len(risk_pct))
for ri in range(1,7):
    vals = risk_pct.get(ri, pd.Series(0, index=risk_pct.index)).fillna(0).values
    ax.bar(x, vals, bottom=bottom, color=rcolors[ri-1], label=f'R{ri}', alpha=0.85)
    bottom += vals
ax.set_xticks(x); ax.set_xticklabels(['Ctrl','Disas','Manm','Ill','Econ'], fontsize=7)
ax.set_ylabel("Share (%)"); ax.set_title("Risk Preference (h3104) by Group")
ax.legend(fontsize=6, loc='upper right', ncol=2)
ax.spines[['top','right']].set_visible(False)

plt.tight_layout()
plt.savefig(f"{OUT}/fig_b3a_2d_sampling.png", dpi=150, bbox_inches='tight')
plt.close()
print("Saved: outputs/2D/LLM/fig_b3a_2d_sampling.png")
print("\nDone.")
