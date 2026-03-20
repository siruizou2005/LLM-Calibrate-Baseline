"""
2D B3a Task 1: Shock-response perception prediction
Input:  demographics (2017 baseline) + shock type/year (or explicitly no shock)
Output: h5103 / h5104 / h5105 predicted independently

Evaluation focus:
  (1) Direction test -- does LLM treatment effect Delta match true sign?
  (2) Group-level JSD -- LLM vs true distribution, compared with B1/B2
  (3) Shock ranking -- Spearman rho of Delta(h5103) across shock types

Output files:
  outputs/2D/LLM/b3a_2d_t1_raw_h5103/h5104/h5105.csv
  outputs/2D/LLM/b3a_2d_predictions.csv
  outputs/2D/LLM/table_b3a_2d_direction.csv
  outputs/2D/LLM/table_b3a_2d_t1_jsd.csv
  outputs/2D/LLM/fig_b3a_2d_t1.png
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.spatial.distance import jensenshannon
from scipy.stats import spearmanr
import os, re, warnings
warnings.filterwarnings("ignore")

from edsl import QuestionMultipleChoice, Survey, Agent, AgentList, Model

BASE = "/Users/zousirui/Desktop/LLM-Calibrate"
OUT  = f"{BASE}/outputs/2D/LLM"
MODEL_NAME = "gemini-3-flash-preview"
REUSE_EXISTING_RAW = True

# -- Variable encoding maps (2017 baseline) -----------------------------------
SEX_MAP    = {1:"Male", 2:"Female"}
EDU_MAP    = {1:"No formal education",2:"Primary school",3:"Middle school",
              4:"High school/vocational",5:"Junior college",
              6:"Bachelor",7:"Master",8:"PhD",9:"Other"}
RURAL_MAP  = {0:"Urban",1:"Rural"}
REGION_MAP = {1:"Eastern China",2:"Central China",3:"Western China",4:"Northeast China"}
CITY_MAP   = {1:"Tier-1 city",2:"Tier-2 city",3:"Tier-3 or below"}
H3104_MAP  = {1:"High risk high return",2:"Slightly above average risk",
              3:"Average risk",4:"Slightly below average risk",
              5:"Low risk no loss",6:"No risk at all"}
SHOCK_EN   = {
    "disaster": "a natural disaster (e.g., flood, earthquake, drought)",
    "manmade":  "a man-made accident (e.g., fire, traffic accident, industrial accident)",
    "illness":  "a serious illness or injury requiring significant medical treatment",
    "econ":     "a severe economic deterioration (e.g., business failure, major income loss)",
    "control":  None,
}

H5103_OPTIONS = ["1. Income far exceeds expenditure",
                 "2. Income slightly exceeds expenditure",
                 "3. Income and expenditure roughly balance",
                 "4. Income slightly below expenditure",
                 "5. Income far below expenditure"]
H5104_OPTIONS = ["1. Increased a lot",
                 "2. Increased a little",
                 "3. Basically unchanged",
                 "4. Decreased a little",
                 "5. Decreased a lot"]
H5105_OPTIONS = H5104_OPTIONS.copy()

# -- 1. Load sample -----------------------------------------------------------
print("Loading sample...")
sample = pd.read_csv(f"{OUT}/b3a_2d_sample.csv")
if "sample_index" not in sample.columns:
    sample = sample.reset_index(drop=True).copy()
    sample.insert(0, "sample_index", sample.index.astype(int))
print(f"  {len(sample)} households across {sample['shock_group'].nunique()} groups")
print(sample['shock_group'].value_counts().to_string())
treated_years = sorted(sample.loc[sample["shock_group"] != "control", "shock_year"].dropna().astype(int).unique().tolist())
expected_rule = "shock_year==2018" if treated_years == [2018] else f"shock_year in {treated_years}"
baseline_manifest_path = f"{BASE}/outputs/2D/baseline/table_2d_baseline_run_manifest.csv"
baseline_comparable = False
if os.path.exists(baseline_manifest_path):
    baseline_manifest = pd.read_csv(baseline_manifest_path)
    if "treated_year_rule" in baseline_manifest.columns:
        baseline_rules = set(baseline_manifest["treated_year_rule"].dropna().astype(str).unique().tolist())
        baseline_comparable = baseline_rules == {expected_rule}
if not baseline_comparable:
    print(
        "  WARNING: direct B1/B2 comparison is disabled because the current B3a sample "
        f"expects baseline rule `{expected_rule}`."
    )

df_full     = pd.read_csv(f"{BASE}/Data-panel/master_panel_tracking.csv")
income_vals = df_full["total_income_17"].dropna().values

def income_pct(x):
    return int(np.round(np.mean(income_vals <= x) * 100))

# -- 2. Build agents ----------------------------------------------------------
def build_instruction(row):
    shock_key = row["shock_group"]
    if shock_key == "control":
        return (
            "You are the head of a Chinese household. "
            "Between 2017 and 2018, your household did NOT experience any major unexpected events "
            "(no natural disasters, accidents, serious illness, or economic deterioration). "
            "Based on your household background, answer the following survey questions "
            "about your household's financial situation in 2018. "
            "Reply with the option number only, no explanation."
        )
    else:
        shock_desc = SHOCK_EN[shock_key]
        yr = row.get("shock_year", "2018")
        yr_str = str(int(yr)) if pd.notna(yr) else "2018"
        return (
            f"You are the head of a Chinese household. "
            f"In {yr_str}, your household experienced {shock_desc}. "
            f"Based on your household background before this event, "
            f"answer the following survey questions about your household's "
            f"financial situation in 2018. "
            f"Reply with the option number only, no explanation."
        )

def build_traits(row):
    pct = income_pct(row["total_income_17"])
    return {
        "gender":                   SEX_MAP.get(int(row["sex_17"]), "Unknown"),
        "age":                      int(row["age_17"]),
        "education":                EDU_MAP.get(int(row["edu_17"]), "Other"),
        "residence_type":           RURAL_MAP.get(int(row["rural_17"]), "Unknown"),
        "province":                 str(row["prov"]),
        "region":                   REGION_MAP.get(int(row["region"]), "Unknown"),
        "city_tier":                CITY_MAP.get(int(row["city_level"]), "Unknown"),
        "annual_income_2017_CNY":   int(row["total_income_17"]),
        "income_national_pct_2017": f"Top {100-pct}%" if pct >= 50 else f"Bottom {pct}%",
        "total_assets_2017_CNY":    int(row["total_asset_17"]),
        "total_debt_2017_CNY":      int(row["total_debt_17"]),
        "has_debt_2017":            "Yes" if row["total_debt_17"] > 0 else "No",
        "risk_preference":          H3104_MAP.get(int(row["h3104"]), "Unknown"),
    }

print("\nBuilding agents...")
agents = AgentList([
    Agent(traits=build_traits(r), instruction=build_instruction(r))
    for _, r in sample.iterrows()
])
print(f"  {len(agents)} agents ready")

# -- 3. Define three survey questions -----------------------------------------
q_h5103 = QuestionMultipleChoice(
    question_name="h5103_pred",
    question_text="[CHFS H5103] Overall, how was your household's income-expenditure balance last year (2018)?",
    question_options=H5103_OPTIONS,
)
q_h5104 = QuestionMultipleChoice(
    question_name="h5104_pred",
    question_text="[CHFS H5104] Compared to 2016, how did your household's total income change last year (2018)?",
    question_options=H5104_OPTIONS,
)
q_h5105 = QuestionMultipleChoice(
    question_name="h5105_pred",
    question_text="[CHFS H5105] Compared to 2016, how did your household's total consumption expenditure change last year (2018)?",
    question_options=H5105_OPTIONS,
)

model = Model(MODEL_NAME, temperature=0.5)

# -- 4. Run 3 independent surveys --------------------------------------------
def run_and_save(question, agents, model, path):
    if REUSE_EXISTING_RAW and os.path.exists(path):
        print(f"  Reusing existing raw results: {path}")
        return pd.read_csv(path)
    print(f"  Running: {question.question_name} ...")
    res = Survey([question]).by(agents).by(model).run()
    df  = res.to_pandas()
    df.to_csv(path, index=False)
    print(f"    Saved -> {path}")
    return df

print("\n=== Task 1: Running 3 independent surveys ===")
raw103 = run_and_save(q_h5103, agents, model, f"{OUT}/b3a_2d_t1_raw_h5103.csv")
raw104 = run_and_save(q_h5104, agents, model, f"{OUT}/b3a_2d_t1_raw_h5104.csv")
raw105 = run_and_save(q_h5105, agents, model, f"{OUT}/b3a_2d_t1_raw_h5105.csv")

# -- 5. Parse prediction values -----------------------------------------------
def parse_pred(df_raw, qname):
    col = f"answer.{qname}"
    if col not in df_raw.columns:
        col = [c for c in df_raw.columns if qname in c and "answer" in c][0]
    def _p(v):
        if pd.isna(v): return np.nan
        m = re.match(r"^\s*([1-5])", str(v))
        return int(m.group(1)) if m else np.nan
    return df_raw[col].apply(_p)

def pred_frame(df_raw, qname, out_col):
    idx_col = "agent.agent_index"
    if idx_col not in df_raw.columns:
        raise ValueError(f"Missing {idx_col} in raw EDSL output for {qname}")
    out = pd.DataFrame({
        "sample_index": pd.to_numeric(df_raw[idx_col], errors="raise").astype(int),
        out_col: parse_pred(df_raw, qname).values,
    })
    if out["sample_index"].duplicated().any():
        raise ValueError(f"Duplicate sample_index detected in raw EDSL output for {qname}")
    return out

sample_keyed = sample[["sample_index","hhid","shock_group","shock_label","h5103","h5104","h5105"]].copy()
preds = (
    sample_keyed
    .merge(pred_frame(raw103, "h5103_pred", "h5103_pred"), on="sample_index", how="left", validate="1:1")
    .merge(pred_frame(raw104, "h5104_pred", "h5104_pred"), on="sample_index", how="left", validate="1:1")
    .merge(pred_frame(raw105, "h5105_pred", "h5105_pred"), on="sample_index", how="left", validate="1:1")
    .rename(columns={"h5103":"h5103_true","h5104":"h5104_true","h5105":"h5105_true"})
)
if len(preds) != len(sample):
    raise ValueError("Prediction merge changed row count; aborting.")
if preds["sample_index"].duplicated().any():
    raise ValueError("sample_index must remain unique after prediction merge.")
preds.to_csv(f"{OUT}/b3a_2d_predictions.csv", index=False)
print(f"\nSaved predictions ({len(preds)} rows)")
for v in ["h5103","h5104","h5105"]:
    miss = preds[f"{v}_pred"].isna().sum()
    print(f"  {v} missing: {miss}")

# -- 6. Evaluation ------------------------------------------------------------
CATS = [1,2,3,4,5]
GROUPS_ORDER = ["control","disaster","manmade","illness","econ"]
GROUP_LABELS = {"control":"Control","disaster":"Disaster",
                "manmade":"Man-made","illness":"Illness","econ":"Econ-deteri."}

# -- 6a. Direction test (using current sample true means) ---------------------
print("\n=== Direction test: treatment effect Delta (based on current sample means) ===")
SAMPLE_MEANS = {}
for grp in GROUPS_ORDER:
    sub = preds[preds["shock_group"]==grp]
    SAMPLE_MEANS[grp] = {v: sub[f"{v}_true"].mean() for v in ["h5103","h5104","h5105"]}
    print(f"  Sample mean [{grp}]: " + ", ".join(f"{v}={SAMPLE_MEANS[grp][v]:.3f}" for v in ["h5103","h5104","h5105"]))

direction_rows = []
for var in ["h5103","h5104","h5105"]:
    ctrl_true_mean = SAMPLE_MEANS["control"][var]
    ctrl_pred_mean = preds[preds["shock_group"]=="control"][f"{var}_pred"].mean()
    for grp in ["disaster","manmade","illness","econ"]:
        sub = preds[preds["shock_group"]==grp]
        true_delta = SAMPLE_MEANS[grp][var] - ctrl_true_mean
        llm_delta  = sub[f"{var}_pred"].mean() - ctrl_pred_mean
        direction_ok = np.sign(llm_delta) == np.sign(true_delta)
        print(f"  {var} | {grp:<10} true_Delta={true_delta:+.3f}  "
              f"LLM_Delta={llm_delta:+.3f}  {'CORRECT' if direction_ok else 'WRONG'}")
        direction_rows.append({
            "variable":var,"shock_group":grp,
            "true_ctrl_mean":  round(ctrl_true_mean,4),
            "true_shock_mean": round(SAMPLE_MEANS[grp][var],4),
            "true_delta":      round(true_delta,4),
            "llm_ctrl_mean":   round(ctrl_pred_mean,4),
            "llm_shock_mean":  round(sub[f"{var}_pred"].mean(),4),
            "llm_delta":       round(llm_delta,4),
            "direction_correct": direction_ok,
        })

df_direction = pd.DataFrame(direction_rows)
df_direction.to_csv(f"{OUT}/table_b3a_2d_direction.csv", index=False)

dir_correct = df_direction["direction_correct"].sum()
dir_total   = len(df_direction)
print(f"\n  Direction correct: {dir_correct}/{dir_total} ({dir_correct/dir_total*100:.0f}%)")

# -- 6b. Group-level JSD -----------------------------------------------------
b12 = None
if baseline_comparable:
    b12 = pd.read_csv(f"{BASE}/outputs/2D/baseline/table_2d_baseline_comparison.csv")
print("\n=== Group-level JSD (LLM vs B1 vs B2) ===")
jsd_rows = []
for var in ["h5103","h5104","h5105"]:
    for grp in GROUPS_ORDER:
        sub = preds[preds["shock_group"]==grp].dropna(subset=[f"{var}_true",f"{var}_pred"])
        if len(sub) == 0: continue
        t_d = sub[f"{var}_true"].astype(int).value_counts(normalize=True).reindex(CATS,fill_value=0).values
        p_d = sub[f"{var}_pred"].astype(int).value_counts(normalize=True).reindex(CATS,fill_value=0).values
        jsd = round(jensenshannon(t_d,p_d,base=2),4)
        acc = round((sub[f"{var}_true"].astype(int)==sub[f"{var}_pred"].astype(int)).mean(),4)
        # B1/B2 baseline (only available for shock groups, not control)
        shock_key_map = {"disaster":"disaster","manmade":"manmade","illness":"illness","econ":"econ"}
        b1_jsd = b2_jsd = np.nan
        if baseline_comparable and grp != "control" and grp in shock_key_map:
            r12 = b12[(b12["shock"]==shock_key_map[grp]) & (b12["target"]==var)]
            if len(r12)>0:
                b1_jsd = round(r12.iloc[0]["B1_JSD"],4)
                b2_jsd = round(r12.iloc[0]["B2_JSD"],4)
        print(f"  {var}|{grp:<10} n={len(sub):3d}  B3a_JSD={jsd:.4f}  "
              f"B1={b1_jsd if pd.notna(b1_jsd) else 'n/a ':>7}  "
              f"B2={b2_jsd if pd.notna(b2_jsd) else 'n/a ':>7}  Acc={acc:.3f}")
        jsd_rows.append({"variable":var,"shock_group":grp,"n":len(sub),
                         "B3a_JSD":jsd,"B3a_Acc":acc,"B1_JSD":b1_jsd,"B2_JSD":b2_jsd,
                         "baseline_comparable": baseline_comparable})

pd.DataFrame(jsd_rows).to_csv(f"{OUT}/table_b3a_2d_t1_jsd.csv", index=False)

# -- 6c. Shock severity ranking test (based on current sample Delta) ----------
print("\n=== Shock severity ranking test (h5103 treatment effect) ===")
# Rank by current sample true Delta
true_deltas_h5103 = {g: SAMPLE_MEANS[g]["h5103"] - SAMPLE_MEANS["control"]["h5103"]
                     for g in ["disaster","manmade","illness","econ"]}
true_rank = {g: sorted(true_deltas_h5103, key=true_deltas_h5103.get, reverse=True).index(g)+1
             for g in true_deltas_h5103}
llm_deltas = {r["shock_group"]:r["llm_delta"]
              for _,r in df_direction[df_direction["variable"]=="h5103"].iterrows()}
llm_rank   = {g: sorted(llm_deltas, key=llm_deltas.get, reverse=True).index(g)+1
              for g in llm_deltas}
shock_list = sorted(true_rank, key=true_rank.get)
true_ranks = [true_rank[g] for g in shock_list]
llm_ranks  = [llm_rank[g] for g in shock_list]
rho = round(spearmanr(true_ranks, llm_ranks).statistic, 4)
print(f"  True rank (h5103 Delta desc): {dict(zip(shock_list,true_ranks))}")
print(f"  LLM  rank (h5103 Delta desc): {dict(zip(shock_list,llm_ranks))}")
print(f"  Spearman rho = {rho}")

# -- 7. Visualization ---------------------------------------------------------
SHOCK_C = {"control":"#27AE60","disaster":"#E74C3C",
           "manmade":"#E67E22","illness":"#9B59B6","econ":"#2C3E50"}
VARS = ["h5103","h5104","h5105"]
VAR_TITLE = ["H5103 Income-Expenditure Balance",
             "H5104 Income Change","H5105 Consumption Change"]

fig = plt.figure(figsize=(16,10))
gs  = gridspec.GridSpec(2,3,figure=fig,hspace=0.52,wspace=0.38)

# Top row: treatment effect Delta comparison (true vs LLM)
for col,(var,title) in enumerate(zip(VARS,VAR_TITLE)):
    ax   = fig.add_subplot(gs[0,col])
    rows = df_direction[df_direction["variable"]==var]
    grps = ["disaster","manmade","illness","econ"]
    x    = np.arange(len(grps))
    w    = 0.35
    true_d = [rows[rows["shock_group"]==g]["true_delta"].values[0] for g in grps]
    llm_d  = [rows[rows["shock_group"]==g]["llm_delta"].values[0]  for g in grps]
    ax.bar(x-w/2, true_d, w, color="#2C7BB6", alpha=0.85, label="True Delta")
    ax.bar(x+w/2, llm_d,  w, color="#D65F5F", alpha=0.85, label="LLM Delta")
    ax.axhline(0, color="k", lw=0.8, ls="--")
    ax.set_xticks(x)
    ax.set_xticklabels(["Disaster","Man-made","Illness","Econ"], fontsize=7.5)
    ax.set_ylabel("Delta (treated - control)")
    ax.set_title(title+"\n(Treatment Effect)", fontsize=8.5, pad=5)
    ax.legend(fontsize=7)
    ax.spines[["top","right"]].set_visible(False)
    # Direction annotation
    for xi,(td,ld) in enumerate(zip(true_d,llm_d)):
        ok = np.sign(td)==np.sign(ld)
        ax.text(xi, max(abs(td),abs(ld))*1.05+0.01, "OK" if ok else "X",
                ha="center",fontsize=9,color="green" if ok else "red")

# Bottom row: group-level JSD (B1/B2/B3a, shock groups only)
jsd_df = pd.DataFrame(jsd_rows)
for col,(var,title) in enumerate(zip(VARS,VAR_TITLE)):
    ax = fig.add_subplot(gs[1,col])
    sub = jsd_df[(jsd_df["variable"]==var) & (jsd_df["shock_group"]!="control")]
    grps_jsd = sub["shock_group"].tolist()
    x2 = np.arange(len(grps_jsd))
    w2 = 0.25
    ax.bar(x2-w2,   sub["B1_JSD"].values, w2, color="#4878CF", alpha=0.85, label="B1 Ord.Logit")
    ax.bar(x2,      sub["B2_JSD"].values, w2, color="#6ACC65", alpha=0.85, label="B2 XGBoost")
    ax.bar(x2+w2,   sub["B3a_JSD"].values,w2, color="#D65F5F", alpha=0.85, label="B3a LLM")
    for xi,v3 in enumerate(sub["B3a_JSD"].values):
        ax.text(xi+w2, v3+0.003, f"{v3:.3f}", ha="center", va="bottom", fontsize=6.5)
    ax.set_xticks(x2)
    ax.set_xticklabels(["Disaster","Man-made","Illness","Econ"], fontsize=7.5)
    ax.set_ylabel("JSD (lower = better)")
    ax.set_title(title+"\n(JSD by Shock Group)", fontsize=8.5, pad=5)
    ax.legend(fontsize=7)
    ax.spines[["top","right"]].set_visible(False)

fig.suptitle(f"2D B3a Task1: Shock Response -- Direction Test & JSD  |  Model: {MODEL_NAME}",
             fontsize=10, y=1.01)
plt.savefig(f"{OUT}/fig_b3a_2d_t1.png", dpi=150, bbox_inches="tight")
plt.close()
print(f"\nSaved: outputs/2D/LLM/fig_b3a_2d_t1.png")
print("Task 1 complete.")
