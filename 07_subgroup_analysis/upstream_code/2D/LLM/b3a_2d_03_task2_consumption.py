"""
2D B3a Task 2: Consumption structure planning by shock type
Input:  demographics (2017 baseline) + shock info + total consumption (2019)
Output: 6-category consumption shares (food/housing/transport/education/medical/other)

Key validation:
  - Does the illness group show a large increase in medical share?
    (True: ~11.7% -> ~41.7%, +30ppt)
  - Are consumption structure shifts directionally consistent with true data?

Output files:
  outputs/2D/LLM/b3a_2d_t2_raw.csv            -- edsl raw results
  outputs/2D/LLM/b3a_2d_t2_consumption.csv    -- per-household: true vs LLM shares
  outputs/2D/LLM/table_b3a_2d_t2_eval.csv     -- group x category MAE
  outputs/2D/LLM/table_b3a_2d_t2_direction.csv -- direction test results
  outputs/2D/LLM/fig_b3a_2d_t2.png            -- stacked bar charts (true vs LLM)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.spatial.distance import jensenshannon
import os, warnings
warnings.filterwarnings("ignore")

from edsl import QuestionNumerical, Survey, Agent, AgentList, Model

BASE = "/Users/zousirui/Desktop/LLM-Calibrate"
OUT  = f"{BASE}/outputs/2D/LLM"
MODEL_NAME = "gemini-3-flash-preview"
REUSE_EXISTING_RAW = True
os.makedirs(OUT, exist_ok=True)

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

# -- 1. Load data -------------------------------------------------------------
print("Loading data...")
sample = pd.read_csv(f"{OUT}/b3a_2d_sample.csv")
if "sample_index" not in sample.columns:
    sample = sample.reset_index(drop=True).copy()
    sample.insert(0, "sample_index", sample.index.astype(int))

CON_COLS = ["food_con","resident_con","travel_con","educ_con","medical_con"]
sample = sample[sample["total_consump_19"] > 0].reset_index(drop=True).copy()
sample["sample_index"] = sample.index.astype(int)
print(f"  {len(sample)} households with positive total consumption (2019)")
print(sample["shock_group"].value_counts().to_string())

# -- 2. Build agents ----------------------------------------------------------
def income_percentile(x, vals):
    return int(np.round(np.mean(vals <= x) * 100))

income_vals = sample["total_income_17"].dropna().values

def build_instruction(row):
    grp = row["shock_group"]
    if grp == "control":
        event_line = "Your household did NOT experience any major unexpected events between 2017 and 2019."
    else:
        shock_desc = SHOCK_EN[grp]
        yr = int(row["shock_year"]) if pd.notna(row["shock_year"]) else 2018
        event_line = (
            f"In {yr}, your household experienced {shock_desc}. "
            f"This was a significant event that affected your household's finances and daily life."
        )
    return (
        "You are the head of a Chinese household in 2019. "
        f"{event_line} "
        "Based on your household background and recent experience, "
        "answer questions about your household's consumption allocation. "
        "Reply with a single number only, no explanation."
    )

def build_traits(row):
    pct = income_percentile(row["total_income_17"], income_vals)
    return {
        "gender":               SEX_MAP.get(int(row["sex_17"]), "Unknown"),
        "age":                  int(row["age_17"]),
        "education":            EDU_MAP.get(int(row["edu_17"]), "Other"),
        "residence_type":       RURAL_MAP.get(int(row["rural_17"]), "Unknown"),
        "province":             str(row["prov"]),
        "region":               REGION_MAP.get(int(row["region"]), "Unknown"),
        "city_tier":            CITY_MAP.get(int(row["city_level"]), "Unknown"),
        "annual_income_CNY_2017":   int(row["total_income_17"]),
        "income_national_pct_2017": f"Top {100-pct}% nationally" if pct >= 50 else f"Bottom {pct}% nationally",
        "total_assets_CNY_2017":    int(row["total_asset_17"]),
        "risk_preference":          H3104_MAP.get(int(row["h3104"]), "Unknown"),
        "annual_consumption_CNY_2019": int(row["total_consump_19"]),
        "shock_group":              row["shock_group"],
    }

print("Building agents...")
agents = AgentList([
    Agent(traits=build_traits(r), instruction=build_instruction(r))
    for _, r in sample.iterrows()
])

# -- 3. Define 6 numerical questions -----------------------------------------
def make_con_question(name, category_en):
    return QuestionNumerical(
        question_name=name,
        question_text=(
            f"Your household's total annual consumption in 2019 is {{annual_consumption_CNY_2019}} CNY. "
            f"What percentage (%) of your total consumption is spent on "
            f"{category_en}? "
            f"Reply with a number between 0 and 100."
        ),
        min_value=0,
        max_value=100,
    )

q_food     = make_con_question("food_pct",     "food and beverages")
q_resident = make_con_question("resident_pct", "housing, rent, mortgage, and utilities")
q_travel   = make_con_question("travel_pct",   "transportation and communication")
q_educ     = make_con_question("educ_pct",     "education and entertainment")
q_medical  = make_con_question("medical_pct",  "healthcare and medical expenses")
q_other    = make_con_question("other_pct",    "all other categories not listed above")

model  = Model(MODEL_NAME, temperature=0.5)
survey = Survey([q_food, q_resident, q_travel, q_educ, q_medical, q_other])

# -- 4. Run survey ------------------------------------------------------------
print(f"\nRunning Task 2 survey (6 questions x {len(agents)} agents)...")
raw_path = f"{OUT}/b3a_2d_t2_raw.csv"
if REUSE_EXISTING_RAW and os.path.exists(raw_path):
    print(f"  Reusing existing raw results: {raw_path}")
    df_raw = pd.read_csv(raw_path)
else:
    results = survey.by(agents).by(model).run()
    df_raw  = results.to_pandas()
    df_raw.to_csv(raw_path, index=False)
    print("  Saved raw results")

# -- 5. Extract predictions and normalize -------------------------------------
def get_col(df, qname):
    col = f"answer.{qname}"
    if col in df.columns:
        return pd.to_numeric(df[col], errors="coerce")
    candidates = [c for c in df.columns if qname in c]
    return pd.to_numeric(df[candidates[0]], errors="coerce") if candidates else pd.Series(np.nan, index=df.index)

def pred_frame(df_raw, qname, out_col):
    idx_col = "agent.agent_index"
    if idx_col not in df_raw.columns:
        raise ValueError(f"Missing {idx_col} in raw EDSL output for {qname}")
    out = pd.DataFrame({
        "sample_index": pd.to_numeric(df_raw[idx_col], errors="raise").astype(int),
        out_col: get_col(df_raw, qname).values,
    })
    if out["sample_index"].duplicated().any():
        raise ValueError(f"Duplicate sample_index detected in raw EDSL output for {qname}")
    return out

pred_df = (
    sample[["sample_index"]]
    .merge(pred_frame(df_raw, "food_pct", "food_pred"), on="sample_index", how="left", validate="1:1")
    .merge(pred_frame(df_raw, "resident_pct", "resident_pred"), on="sample_index", how="left", validate="1:1")
    .merge(pred_frame(df_raw, "travel_pct", "travel_pred"), on="sample_index", how="left", validate="1:1")
    .merge(pred_frame(df_raw, "educ_pct", "educ_pred"), on="sample_index", how="left", validate="1:1")
    .merge(pred_frame(df_raw, "medical_pct", "medical_pred"), on="sample_index", how="left", validate="1:1")
    .merge(pred_frame(df_raw, "other_pct", "other_pred"), on="sample_index", how="left", validate="1:1")
)
if len(pred_df) != len(sample):
    raise ValueError("Consumption prediction merge changed row count; aborting.")
if pred_df["sample_index"].duplicated().any():
    raise ValueError("sample_index must remain unique after consumption merge.")

# Normalize: 6 categories sum to 100%
pred_cols = ["food_pred","resident_pred","travel_pred","educ_pred","medical_pred","other_pred"]
pred_sum = pred_df[pred_cols].sum(axis=1).replace(0, np.nan)
for c in pred_cols:
    pred_df[c] = pred_df[c] / pred_sum * 100

# True shares
for c in CON_COLS:
    sample[c + "_true_pct"] = sample[c] / sample["total_consump_19"] * 100
sample["other_true_pct"] = np.maximum(
    100 - sample[[c + "_true_pct" for c in CON_COLS]].sum(axis=1), 0)

true_pct_df = sample[[c + "_true_pct" for c in CON_COLS] + ["other_true_pct"]].reset_index(drop=True)
true_pct_df.columns = [c.replace("_con_true_pct","_true_pct") for c in true_pct_df.columns]

result_df = pd.concat([
    sample[["sample_index","shock_group","shock_label","total_income_17","total_consump_19"]].reset_index(drop=True),
    true_pct_df,
    pred_df[pred_cols].reset_index(drop=True),
], axis=1)
result_df.to_csv(f"{OUT}/b3a_2d_t2_consumption.csv", index=False)
print(f"  Saved consumption predictions ({len(result_df)} rows)")

# -- 6. Evaluation: group x category means + direction test -------------------
CATS = ["food","resident","travel","educ","medical","other"]
CAT_EN = ["Food","Housing","Transport","Education","Medical","Other"]

print("\n=== Task 2: Consumption structure -- group x category means ===")
groups = ["control","disaster","manmade","illness","econ"]
eval_rows = []

for grp in groups:
    sub = result_df[result_df["shock_group"]==grp]
    if len(sub) == 0:
        continue
    row_dict = {"shock_group": grp, "n": len(sub)}
    for cat in CATS:
        true_col = f"{cat}_true_pct"
        pred_col = f"{cat}_pred"
        t_mean = sub[true_col].mean()
        p_mean = sub[pred_col].mean()
        mae    = np.abs(sub[true_col] - sub[pred_col]).mean()
        row_dict[f"{cat}_true_mean"] = round(t_mean, 2)
        row_dict[f"{cat}_pred_mean"] = round(p_mean, 2)
        row_dict[f"{cat}_mae"]       = round(mae, 2)
    eval_rows.append(row_dict)

eval_df = pd.DataFrame(eval_rows)
eval_df.to_csv(f"{OUT}/table_b3a_2d_t2_eval.csv", index=False)

# Print medical share comparison
print("\n=== Medical share -- direction test ===")
print(f"{'Group':<12} {'True':>8} {'LLM':>8} {'MAE':>8}")
ctrl_true = result_df[result_df["shock_group"]=="control"]["medical_true_pct"].mean()
ctrl_pred = result_df[result_df["shock_group"]=="control"]["medical_pred"].mean()
for grp in groups:
    sub = result_df[result_df["shock_group"]==grp]
    if len(sub) == 0:
        continue
    t = sub["medical_true_pct"].mean()
    p = sub["medical_pred"].mean()
    m = np.abs(sub["medical_true_pct"] - sub["medical_pred"]).mean()
    print(f"  {grp:<12} {t:>8.2f} {p:>8.2f} {m:>8.2f}")

print(f"\n  Illness Delta (True): {result_df[result_df['shock_group']=='illness']['medical_true_pct'].mean() - ctrl_true:+.2f}ppt")
print(f"  Illness Delta (LLM):  {result_df[result_df['shock_group']=='illness']['medical_pred'].mean() - ctrl_pred:+.2f}ppt")

# -- 7. Direction test: Delta sign consistency per shock x category -----------
print("\n=== Direction test: LLM Delta vs true Delta (each shock vs control) ===")
ctrl = result_df[result_df["shock_group"]=="control"]
direction_rows = []
for grp in ["disaster","manmade","illness","econ"]:
    sub = result_df[result_df["shock_group"]==grp]
    if len(sub) == 0:
        continue
    for cat in CATS:
        true_col = f"{cat}_true_pct"
        pred_col = f"{cat}_pred"
        true_delta = sub[true_col].mean() - ctrl[true_col].mean()
        pred_delta = sub[pred_col].mean() - ctrl[pred_col].mean()
        correct = np.sign(true_delta) == np.sign(pred_delta)
        direction_rows.append({
            "shock_group": grp,
            "category": cat,
            "true_delta": round(true_delta, 3),
            "llm_delta":  round(pred_delta, 3),
            "direction_correct": correct,
        })

dir_df = pd.DataFrame(direction_rows)
dir_df.to_csv(f"{OUT}/table_b3a_2d_t2_direction.csv", index=False)
n_correct = dir_df["direction_correct"].sum()
n_total   = len(dir_df)
print(f"  Direction accuracy: {n_correct}/{n_total} = {n_correct/n_total*100:.1f}%")
print(dir_df[["shock_group","category","true_delta","llm_delta","direction_correct"]].to_string(index=False))

# -- 8. Visualization ---------------------------------------------------------
SHOCK_COLORS = {
    "control": "#27AE60", "disaster": "#E74C3C",
    "manmade": "#E67E22", "illness":  "#9B59B6", "econ": "#2C3E50"
}
STACK_COLORS = ["#4878CF","#6ACC65","#D65F5F","#EDC948","#B07AA1","#A8A8A8"]
GROUP_LABELS = {
    "control":"Control","disaster":"Disaster","manmade":"Man-made",
    "illness":"Illness","econ":"Economic"
}

fig = plt.figure(figsize=(16, 10))
gs  = gridspec.GridSpec(2, 2, figure=fig, hspace=0.45, wspace=0.35)

# (A) True consumption structure stacked bar
ax1 = fig.add_subplot(gs[0, 0])
x = np.arange(len(groups))
true_cols = ["food_true_pct","resident_true_pct","travel_true_pct",
             "educ_true_pct","medical_true_pct","other_true_pct"]
bottom = np.zeros(len(groups))
for i, (col, lbl) in enumerate(zip(true_cols, CAT_EN)):
    vals = [result_df[result_df["shock_group"]==g][col].mean() for g in groups]
    ax1.bar(x, vals, bottom=bottom, color=STACK_COLORS[i], alpha=0.88, label=lbl)
    bottom += np.array(vals)
ax1.set_xticks(x)
ax1.set_xticklabels([GROUP_LABELS[g] for g in groups], fontsize=8)
ax1.set_ylabel("Share of consumption (%)")
ax1.set_title("True Consumption Structure by Shock Group", pad=6)
ax1.legend(fontsize=7, loc="upper right", ncol=2)
ax1.spines[["top","right"]].set_visible(False)

# (B) LLM predicted consumption structure stacked bar
ax2 = fig.add_subplot(gs[0, 1])
pred_cols = ["food_pred","resident_pred","travel_pred","educ_pred","medical_pred","other_pred"]
bottom = np.zeros(len(groups))
for i, (col, lbl) in enumerate(zip(pred_cols, CAT_EN)):
    vals = [result_df[result_df["shock_group"]==g][col].mean() for g in groups]
    ax2.bar(x, vals, bottom=bottom, color=STACK_COLORS[i], alpha=0.88, label=lbl)
    bottom += np.array(vals)
ax2.set_xticks(x)
ax2.set_xticklabels([GROUP_LABELS[g] for g in groups], fontsize=8)
ax2.set_ylabel("Share of consumption (%)")
ax2.set_title("LLM-Predicted Consumption Structure by Shock Group", pad=6)
ax2.legend(fontsize=7, loc="upper right", ncol=2)
ax2.spines[["top","right"]].set_visible(False)

# (C) Medical share line chart comparison
ax3 = fig.add_subplot(gs[1, 0])
true_med = [result_df[result_df["shock_group"]==g]["medical_true_pct"].mean() for g in groups]
pred_med = [result_df[result_df["shock_group"]==g]["medical_pred"].mean() for g in groups]
ax3.plot(range(len(groups)), true_med, "o-", color="#4878CF", lw=2.5, ms=8, label="True (CHFS)")
ax3.plot(range(len(groups)), pred_med, "s--", color="#D65F5F", lw=2.5, ms=8, label="LLM Prediction")
ax3.set_xticks(range(len(groups)))
ax3.set_xticklabels([GROUP_LABELS[g] for g in groups], fontsize=8)
ax3.set_ylabel("Medical share of consumption (%)")
ax3.set_title("Medical Expenditure Share by Shock Group\n(Key Direction Test)", pad=6)
ax3.legend(fontsize=8)
ax3.spines[["top","right"]].set_visible(False)

# (D) Direction accuracy by shock group
ax4 = fig.add_subplot(gs[1, 1])
shock_groups_plot = ["disaster","manmade","illness","econ"]
correct_rates = []
for grp in shock_groups_plot:
    sub = dir_df[dir_df["shock_group"]==grp]
    correct_rates.append(sub["direction_correct"].mean() * 100)
colors_plot = [SHOCK_COLORS[g] for g in shock_groups_plot]
bars = ax4.bar(range(len(shock_groups_plot)), correct_rates, color=colors_plot, alpha=0.85)
for bar, val in zip(bars, correct_rates):
    ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
             f"{val:.0f}%", ha="center", fontsize=9)
ax4.axhline(50, color="gray", ls="--", lw=1, alpha=0.7, label="Random baseline (50%)")
ax4.set_xticks(range(len(shock_groups_plot)))
ax4.set_xticklabels([GROUP_LABELS[g] for g in shock_groups_plot], fontsize=8)
ax4.set_ylabel("Direction Accuracy (%)")
ax4.set_ylim(0, 115)
ax4.set_title("Consumption Structure Direction Accuracy\n(6 categories per shock group)", pad=6)
ax4.legend(fontsize=8)
ax4.spines[["top","right"]].set_visible(False)

fig.suptitle(f"2D B3a Task 2: Consumption Structure by Shock Type  |  Model: {MODEL_NAME}",
             fontsize=11, y=1.01)
plt.savefig(f"{OUT}/fig_b3a_2d_t2.png", dpi=150, bbox_inches="tight")
plt.close()
print(f"\nSaved: outputs/2D/LLM/fig_b3a_2d_t2.png")
print("Task 2 complete.")
