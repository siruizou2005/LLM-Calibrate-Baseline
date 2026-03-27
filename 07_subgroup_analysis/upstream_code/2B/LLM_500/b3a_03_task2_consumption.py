"""
B3a Task 2: Consumption structure planning
Model: gemini-3-flash-preview (via edsl)
Input:  demographics + household annual total consumption
Output: 5-category consumption shares (food/housing/transport/education/medical),
        post-hoc normalized with residual category 'other'

Output files:
  outputs/2B/LLM/b3a_t2_raw.csv            -- edsl raw results
  outputs/2B/LLM/b3a_t2_consumption.csv    -- per household: true shares + LLM shares
  outputs/2B/LLM/table_b3a_t2_engel.csv    -- Engel coefficient: LLM vs true (by income quintile)
  outputs/2B/LLM/table_b3a_t2_eval.csv     -- MAE + JSD per category
  outputs/2B/LLM/fig_b3a_t2.png            -- Engel curve + stacked consumption structure
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.spatial.distance import jensenshannon
import os, warnings
warnings.filterwarnings("ignore")

from edsl import QuestionNumerical, Survey, Agent, AgentList, Model

BASE = "/Users/zousirui/Desktop/Berkeley/暑研/LLM-Calibrate"
OUT  = f"{BASE}/outputs/2B/LLM_500"
MODEL_NAME = "gemini-3-flash-preview"

SEX_MAP    = {1: "Male", 2: "Female"}
EDU_MAP    = {1: "No formal education", 2: "Primary school", 3: "Middle school",
              4: "High school/vocational", 5: "Junior college",
              6: "Bachelor", 7: "Master", 8: "PhD", 9: "Other"}
RURAL_MAP  = {0: "Urban", 1: "Rural"}
REGION_MAP = {1: "Eastern", 2: "Central", 3: "Western", 4: "Northeast"}
CITY_MAP   = {1: "Tier-1 city", 2: "Tier-2 city", 3: "Tier-3 or below"}
H3104_MAP  = {1: "High risk high return", 2: "Slightly above average risk",
              3: "Average risk", 4: "Slightly below average risk",
              5: "Low risk no loss", 6: "No risk at all"}

# -- 1. Load data -------------------------------------------------------------
print("Loading data...")
sample   = pd.read_csv(f"{OUT}/b3a_sample_500.csv")
df_full  = pd.read_csv(f"{BASE}/Data-panel/master_panel.csv")
income_vals = df_full["total_income_19"].dropna().values

def income_percentile(x):
    return int(np.round(np.mean(income_vals <= x) * 100))

CON_COLS = ["food_con", "resident_con", "travel_con", "educ_con", "medical_con"]
sample = sample[sample["total_consump_19"] > 0].reset_index(drop=True)
print(f"  {len(sample)} households with positive total consumption")

# -- 2. Build agents ----------------------------------------------------------
AGENT_INSTRUCTION = (
    "You are the head of a Chinese household. "
    "Based on your household background, answer survey questions about your household's consumption allocation. "
    "Reply with a single number only, no explanation."
)

def build_traits(row):
    pct = income_percentile(row["total_income_19"])
    return {
        "gender":               SEX_MAP.get(int(row["sex_19"]), "Unknown"),
        "age":                  int(row["age_19"]),
        "education":            EDU_MAP.get(int(row["edu_19"]), "Other"),
        "residence_type":       RURAL_MAP.get(int(row["rural"]), "Unknown"),
        "province":             str(row["prov"]),
        "region":               REGION_MAP.get(int(row["region"]), "Unknown"),
        "city_tier":            CITY_MAP.get(int(row["city_level"]), "Unknown"),
        "annual_income_CNY":    int(row["total_income_19"]),
        "income_national_pct":  f"Top {100-pct}% nationally" if pct >= 50 else f"Bottom {pct}% nationally",
        "total_assets_CNY":     int(row["total_asset_19"]),
        "total_debt_CNY":       int(row["total_debt_19"]),
        "has_debt":             "Yes" if row["total_debt_19"] > 0 else "No",
        "risk_preference":      H3104_MAP.get(int(row["h3104"]), "Unknown"),
        "financial_attention_1to5": int(row["h3101"]),
        "annual_consumption_CNY": int(row["total_consump_19"]),
    }

print("Building agents...")
agents = AgentList([Agent(traits=build_traits(r), instruction=AGENT_INSTRUCTION)
                    for _, r in sample.iterrows()])

# -- 3. Define 5 numerical questions ------------------------------------------
def make_con_question(name, category_en):
    return QuestionNumerical(
        question_name=name,
        question_text=(
            f"Your household's total annual consumption is {{annual_consumption_CNY}} CNY. "
            f"What percentage (%) of your total consumption is spent on "
            f"{category_en}? "
            f"Reply with a number between 0 and 100."
        ),
        min_value=0,
        max_value=100,
    )

q_food     = make_con_question("food_pct",     "food and beverages")
q_resident = make_con_question("resident_pct", "housing (rent/mortgage/utilities)")
q_travel   = make_con_question("travel_pct",   "transportation and communication")
q_educ     = make_con_question("educ_pct",     "education and entertainment")
q_medical  = make_con_question("medical_pct",  "healthcare and medical")

model  = Model(MODEL_NAME)
survey = Survey([q_food, q_resident, q_travel, q_educ, q_medical])

# -- 4. Run survey ------------------------------------------------------------
print("\nRunning Task 2 survey (5 questions x 200 agents)...")
results = survey.by(agents).by(model).run()
df_raw  = results.to_pandas()
# Sort by agent_index to guarantee alignment with sample row order
if "agent.agent_index" in df_raw.columns:
    df_raw = df_raw.sort_values("agent.agent_index").reset_index(drop=True)
df_raw.to_csv(f"{OUT}/b3a_t2_raw.csv", index=False)
print("  Saved raw results")

# -- 5. Extract predictions and normalize -------------------------------------
def get_col(df, qname):
    col = f"answer.{qname}"
    if col in df.columns:
        return pd.to_numeric(df[col], errors="coerce")
    candidates = [c for c in df.columns if qname in c]
    return pd.to_numeric(df[candidates[0]], errors="coerce") if candidates else pd.Series(np.nan, index=df.index)

pred_food     = get_col(df_raw, "food_pct")
pred_resident = get_col(df_raw, "resident_pct")
pred_travel   = get_col(df_raw, "travel_pct")
pred_educ     = get_col(df_raw, "educ_pct")
pred_medical  = get_col(df_raw, "medical_pct")

pred_df = pd.DataFrame({
    "food_pred":     pred_food.values,
    "resident_pred": pred_resident.values,
    "travel_pred":   pred_travel.values,
    "educ_pred":     pred_educ.values,
    "medical_pred":  pred_medical.values,
})

# Normalize: scale down only when 5-category sum exceeds 100;
# when sum <= 100 keep raw values and assign the remainder to other_pred.
# Do NOT normalize to 100% first -- that forces other_pred to ~0.
pred_sum_raw = pred_df.sum(axis=1)
scale = pred_sum_raw.clip(lower=100).replace(0, np.nan) / 100  # >1 when over; =1 when under
for c in pred_df.columns:
    pred_df[c] = pred_df[c] / scale
pred_df["other_pred"] = np.maximum(100 - pred_df[
    ["food_pred","resident_pred","travel_pred","educ_pred","medical_pred"]].sum(axis=1), 0)

# Compute true shares
for c in CON_COLS:
    sample[c + "_true_pct"] = sample[c] / sample["total_consump_19"] * 100
sample["other_true_pct"] = np.maximum(
    100 - sample[[c + "_true_pct" for c in CON_COLS]].sum(axis=1), 0)

true_pct_df = sample[[c + "_true_pct" for c in CON_COLS] + ["other_true_pct"]].reset_index(drop=True)
# Rename columns: food_con_true_pct -> food_true_pct
true_pct_df.columns = [c.replace("_con_true_pct", "_true_pct") for c in true_pct_df.columns]

result_df = pd.concat([
    sample[["hhid","total_income_19","total_consump_19"]].reset_index(drop=True),
    true_pct_df,
    pred_df.reset_index(drop=True),
], axis=1)
result_df.to_csv(f"{OUT}/b3a_t2_consumption.csv", index=False)
print(f"  Saved consumption predictions ({len(result_df)} rows)")

# -- 6. Evaluation: MAE + JSD per category ------------------------------------
CAT_MAP = {"food":     "Food",
           "resident": "Housing",
           "travel":   "Transport & Comm.",
           "educ":     "Education & Ent.",
           "medical":  "Healthcare",
           "other":    "Other"}
print("\n=== Task 2 evaluation: consumption shares ===")
eval_rows = []
for key, cat_name in CAT_MAP.items():
    pred_col = f"{key}_pred" if key != "other" else "other_pred"
    # Use row-level mask to align true and predicted values from the same household
    mask = result_df[f"{key}_true_pct"].notna() & result_df[pred_col].notna()
    t = result_df.loc[mask, f"{key}_true_pct"].values
    p = result_df.loc[mask, pred_col].values
    mae = np.abs(t - p).mean()
    # JSD on 20-bin histograms over [0, 100]
    bins = np.linspace(0, 100, 21)
    t_hist, _ = np.histogram(t, bins=bins, density=True)
    p_hist, _ = np.histogram(p, bins=bins, density=True)
    t_hist = t_hist / t_hist.sum() if t_hist.sum() > 0 else t_hist
    p_hist = p_hist / p_hist.sum() if p_hist.sum() > 0 else p_hist
    jsd = jensenshannon(t_hist + 1e-9, p_hist + 1e-9, base=2)
    mean_true = t.mean()
    mean_pred = p.mean()
    print(f"  {cat_name:<20}  true_mean={mean_true:.1f}%  llm_mean={mean_pred:.1f}%  "
          f"MAE={mae:.2f}ppt  JSD={jsd:.3f}")
    eval_rows.append({"category": cat_name, "true_mean_pct": round(mean_true, 2),
                      "pred_mean_pct": round(mean_pred, 2),
                      "MAE_ppt": round(mae, 3), "JSD": round(jsd, 4)})

pd.DataFrame(eval_rows).to_csv(f"{OUT}/table_b3a_t2_eval.csv", index=False)

# -- 7. Engel coefficient by income quintile ----------------------------------
result_df["income_q"] = pd.qcut(result_df["total_income_19"], 5,
                                 labels=["Q1\n(lowest)", "Q2", "Q3", "Q4", "Q5\n(highest)"])
engel = result_df.groupby("income_q", observed=True).agg(
    true_food_pct=("food_true_pct", "mean"),
    pred_food_pct=("food_pred", "mean"),
).reset_index()
engel.to_csv(f"{OUT}/table_b3a_t2_engel.csv", index=False)
print("\nEngel coefficient (food share) by income quintile:")
print(engel.to_string(index=False))

# -- 8. Visualization ---------------------------------------------------------
BLUE  = "#4878CF"
CORAL = "#D65F5F"
fig = plt.figure(figsize=(14, 10))
gs  = gridspec.GridSpec(2, 2, figure=fig, hspace=0.45, wspace=0.38)

# (A) Engel coefficient curve
ax1 = fig.add_subplot(gs[0, 0])
qs = engel["income_q"].astype(str)
ax1.plot(range(len(engel)), engel["true_food_pct"], "o-", color=BLUE,  lw=2, ms=7, label="True (CHFS)")
ax1.plot(range(len(engel)), engel["pred_food_pct"], "s--", color=CORAL, lw=2, ms=7, label="LLM Prediction")
ax1.set_xticks(range(len(engel)))
ax1.set_xticklabels(engel["income_q"], fontsize=8)
ax1.set_ylabel("Food share of total consumption (%)")
ax1.set_title("Engel Coefficient by Income Quintile", pad=6)
ax1.legend(fontsize=8)
ax1.spines[["top","right"]].set_visible(False)

# (B) Mean share per category
ax2 = fig.add_subplot(gs[0, 1])
cats_en = ["food", "resident", "travel", "educ", "medical", "other"]
true_means = [result_df[f"{c}_true_pct"].mean() if c != "other"
              else result_df["other_true_pct"].mean() for c in cats_en]
pred_means = [result_df[f"{c}_pred"].mean() if c != "other"
              else result_df["other_pred"].mean() for c in cats_en]
x = np.arange(len(cats_en))
w = 0.35
ax2.bar(x - w/2, true_means, w, color=BLUE,  alpha=0.85, label="True")
ax2.bar(x + w/2, pred_means, w, color=CORAL, alpha=0.85, label="LLM")
ax2.set_xticks(x)
ax2.set_xticklabels(["Food","Housing","Transport","Education","Medical","Other"], fontsize=7.5)
ax2.set_ylabel("Share of consumption (%)")
ax2.set_title("Consumption Structure: Mean Shares", pad=6)
ax2.legend(fontsize=8)
ax2.spines[["top","right"]].set_visible(False)

# (C)(D) Stacked consumption structure by income quintile: true vs LLM
STACK_COLORS = ["#4878CF","#6ACC65","#D65F5F","#EDC948","#B07AA1","#A8A8A8"]

def stacked_bar(ax, groups, data_cols, title):
    bottom = np.zeros(len(groups))
    for i, col in enumerate(data_cols):
        vals = result_df.groupby("income_q", observed=True)[col].mean().values
        ax.bar(range(len(groups)), vals, bottom=bottom,
               color=STACK_COLORS[i], alpha=0.88,
               label=["Food","Housing","Transport","Educ","Medical","Other"][i])
        bottom += vals
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels(groups, fontsize=8)
    ax.set_ylabel("Share (%)")
    ax.set_ylim(0, 110)
    ax.set_title(title, pad=6)
    ax.spines[["top","right"]].set_visible(False)

income_groups = engel["income_q"].tolist()

ax3 = fig.add_subplot(gs[1, 0])
stacked_bar(ax3, income_groups,
            ["food_true_pct","resident_true_pct","travel_true_pct",
             "educ_true_pct","medical_true_pct","other_true_pct"],
            "True Consumption Structure by Income Quintile")
ax3.legend(fontsize=7, loc="upper right")

ax4 = fig.add_subplot(gs[1, 1])
stacked_bar(ax4, income_groups,
            ["food_pred","resident_pred","travel_pred",
             "educ_pred","medical_pred","other_pred"],
            "LLM-Predicted Consumption Structure by Income Quintile")
ax4.legend(fontsize=7, loc="upper right")

fig.suptitle(f"B3a Task 2: Consumption Structure Planning  |  Model: {MODEL_NAME}",
             fontsize=11, y=1.01)
plt.savefig(f"{OUT}/fig_b3a_t2.png", dpi=150, bbox_inches="tight")
plt.close()
print(f"\nSaved: outputs/2B/LLM/fig_b3a_t2.png")
print("Task 2 complete.")
