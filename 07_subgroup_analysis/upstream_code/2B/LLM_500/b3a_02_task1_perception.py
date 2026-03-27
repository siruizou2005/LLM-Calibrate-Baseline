"""
B3a Task 1: Perception variable prediction
Model: gemini-3-flash-preview (via edsl)
Input:  demographics + objective economic conditions (no h51xx variables)
Output: independent predictions for h5103 / h5104 / h5105

Each target variable is run as a separate Survey to avoid cross-question contamination.

Output files:
  outputs/2B/LLM/b3a_t1_raw_h5103.csv     -- edsl raw results (h5103)
  outputs/2B/LLM/b3a_t1_raw_h5104.csv
  outputs/2B/LLM/b3a_t1_raw_h5105.csv
  outputs/2B/LLM/b3a_t1_predictions.csv   -- merged: hhid + true + predicted values
  outputs/2B/LLM/table_b3a_t1_eval.csv    -- JSD / Accuracy / MAE / Spearman
  outputs/2B/LLM/fig_b3a_t1_dist.png      -- distribution comparison figure
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial.distance import jensenshannon
from scipy.stats import spearmanr
import os, re, warnings
warnings.filterwarnings("ignore")

from edsl import QuestionMultipleChoice, Survey, Agent, AgentList, Model

# -- Path configuration -------------------------------------------------------
BASE   = "/Users/zousirui/Desktop/Berkeley/暑研/LLM-Calibrate"
OUT    = f"{BASE}/outputs/2B/LLM_500"
os.makedirs(OUT, exist_ok=True)

MODEL_NAME = "gemini-3-flash-preview"

# -- Encoding maps ------------------------------------------------------------
SEX_MAP = {1: "Male", 2: "Female"}

EDU_MAP = {
    1: "No formal education",
    2: "Primary school",
    3: "Middle school",
    4: "High school/vocational",
    5: "Junior college",
    6: "Bachelor",
    7: "Master",
    8: "PhD",
    9: "Other",
}

RURAL_MAP  = {0: "Urban", 1: "Rural"}
REGION_MAP = {1: "Eastern China", 2: "Central China", 3: "Western China", 4: "Northeast China"}
CITY_MAP   = {1: "Tier-1 city", 2: "Tier-2 city", 3: "Tier-3 or below"}

H3104_MAP = {
    1: "High risk high return",
    2: "Slightly above average risk",
    3: "Average risk",
    4: "Slightly below average risk",
    5: "Low risk no loss",
    6: "No risk at all",
}

H5103_OPTIONS = [
    "1. Income far exceeds expenditure",
    "2. Income slightly exceeds expenditure",
    "3. Income and expenditure roughly balance",
    "4. Income slightly below expenditure",
    "5. Income far below expenditure",
]

H5104_OPTIONS = [
    "1. Increased a lot",
    "2. Increased a little",
    "3. Basically unchanged",
    "4. Decreased a little",
    "5. Decreased a lot",
]

H5105_OPTIONS = H5104_OPTIONS.copy()

# -- 1. Load sample -----------------------------------------------------------
print("Loading sample...")
sample = pd.read_csv(f"{OUT}/b3a_sample_500.csv")
print(f"  {len(sample)} households")

# Compute income percentile from full dataset
df_full = pd.read_csv(f"{BASE}/Data-panel/master_panel.csv")
income_vals = df_full["total_income_19"].dropna().values

def income_percentile(x):
    return int(np.round(np.mean(income_vals <= x) * 100))

# -- 2. Build agent traits ----------------------------------------------------
AGENT_INSTRUCTION = (
    "You are the head of a Chinese household. "
    "Based on your personal and household background, answer survey questions "
    "about your household's financial situation. "
    "Reply with the option number and text only (e.g. '3. Income and expenditure roughly balance'), "
    "no explanation needed."
)

def build_traits(row):
    pct = income_percentile(row["total_income_19"])
    return {
        "gender":                   SEX_MAP.get(int(row["sex_19"]), "Unknown"),
        "age":                      int(row["age_19"]),
        "education":                EDU_MAP.get(int(row["edu_19"]), "Other"),
        "residence_type":           RURAL_MAP.get(int(row["rural"]), "Unknown"),
        "province":                 str(row["prov"]),
        "region":                   REGION_MAP.get(int(row["region"]), "Unknown"),
        "city_tier":                CITY_MAP.get(int(row["city_level"]), "Unknown"),
        "annual_income_CNY":        int(row["total_income_19"]),
        "income_national_pct":      f"Top {100-pct}% nationally" if pct >= 50 else f"Bottom {pct}% nationally",
        "total_assets_CNY":         int(row["total_asset_19"]),
        "total_debt_CNY":           int(row["total_debt_19"]),
        "has_debt":                 "Yes" if row["total_debt_19"] > 0 else "No",
        "risk_preference":          H3104_MAP.get(int(row["h3104"]), "Unknown"),
        "financial_attention_1to5": int(row["h3101"]),
    }

print("Building agents...")
agents = AgentList([
    Agent(traits=build_traits(row), instruction=AGENT_INSTRUCTION)
    for _, row in sample.iterrows()
])
print(f"  {len(agents)} agents ready")

# -- 3. Define three survey questions -----------------------------------------
q_h5103 = QuestionMultipleChoice(
    question_name="h5103_pred",
    question_text=(
        "[CHFS Survey H5103] "
        "Overall, how was your household's income-expenditure balance last year (2018)?"
    ),
    question_options=H5103_OPTIONS,
)

q_h5104 = QuestionMultipleChoice(
    question_name="h5104_pred",
    question_text=(
        "[CHFS Survey H5104] "
        "Compared to 2016, how did your household's total income change last year (2018)?"
    ),
    question_options=H5104_OPTIONS,
)

q_h5105 = QuestionMultipleChoice(
    question_name="h5105_pred",
    question_text=(
        "[CHFS Survey H5105] "
        "Compared to 2016, how did your household's total consumption expenditure change last year (2018)?"
    ),
    question_options=H5105_OPTIONS,
)

model = Model(MODEL_NAME)

# -- 4. Run three independent surveys (avoid cross-question contamination) ----
def run_survey(question, agents, model, save_path):
    """Run a single-question Survey, sort by agent_index, save raw results, return DataFrame."""
    print(f"  Running survey: {question.question_name} ...")
    results = Survey([question]).by(agents).by(model).run()
    df_raw  = results.to_pandas()
    # Sort by agent_index to guarantee alignment with sample row order
    if "agent.agent_index" in df_raw.columns:
        df_raw = df_raw.sort_values("agent.agent_index").reset_index(drop=True)
    df_raw.to_csv(save_path, index=False)
    print(f"    Saved raw -> {save_path}")
    return df_raw

def parse_answer(series):
    """Extract integer 1-5 from option text (e.g. '3. Balanced'); return NaN on failure."""
    def _parse(val):
        if pd.isna(val):
            return np.nan
        m = re.match(r"^\s*([1-5])", str(val))
        return int(m.group(1)) if m else np.nan
    return series.apply(_parse)

print("\n=== Task 1: Running three independent surveys ===")
raw_h5103 = run_survey(q_h5103, agents, model, f"{OUT}/b3a_t1_raw_h5103.csv")
raw_h5104 = run_survey(q_h5104, agents, model, f"{OUT}/b3a_t1_raw_h5104.csv")
raw_h5105 = run_survey(q_h5105, agents, model, f"{OUT}/b3a_t1_raw_h5105.csv")

# -- 5. Extract predictions and merge with true values ------------------------
def extract_pred(df_raw, q_name):
    col = f"answer.{q_name}"
    if col not in df_raw.columns:
        candidates = [c for c in df_raw.columns if q_name in c and "answer" in c]
        col = candidates[0] if candidates else None
    if col is None:
        raise ValueError(f"Cannot find answer column for {q_name}. Columns: {df_raw.columns.tolist()}")
    return parse_answer(df_raw[col])

pred_h5103 = extract_pred(raw_h5103, "h5103_pred")
pred_h5104 = extract_pred(raw_h5104, "h5104_pred")
pred_h5105 = extract_pred(raw_h5105, "h5105_pred")

preds = pd.DataFrame({
    "hhid":       sample["hhid"].values,
    "h5103_true": sample["h5103"].values,
    "h5103_pred": pred_h5103.values,
    "h5104_true": sample["h5104"].values,
    "h5104_pred": pred_h5104.values,
    "h5105_true": sample["h5105"].values,
    "h5105_pred": pred_h5105.values,
})
preds.to_csv(f"{OUT}/b3a_t1_predictions.csv", index=False)
print(f"\nSaved predictions -> outputs/2B/LLM/b3a_t1_predictions.csv")
print(f"  Missing predictions: h5103={preds['h5103_pred'].isna().sum()}, "
      f"h5104={preds['h5104_pred'].isna().sum()}, h5105={preds['h5105_pred'].isna().sum()}")

# -- 6. Evaluation ------------------------------------------------------------
CATS = [1, 2, 3, 4, 5]

def evaluate_var(true_series, pred_series, name):
    mask = pred_series.notna() & true_series.notna()
    t = true_series[mask].astype(int)
    p = pred_series[mask].astype(int)
    n = mask.sum()

    t_dist = t.value_counts(normalize=True).reindex(CATS, fill_value=0).values
    p_dist = p.value_counts(normalize=True).reindex(CATS, fill_value=0).values
    jsd    = round(jensenshannon(t_dist, p_dist, base=2), 4)
    acc    = round((t == p).mean(), 4)
    mae    = round((t - p).abs().mean(), 4)
    sp_rho = round(spearmanr(t, p).statistic, 4)

    return {
        "variable": name, "n_valid": int(n),
        "JSD": jsd, "Accuracy": acc, "MAE": mae, "Spearman_rho": sp_rho,
        "true_dist": t_dist.tolist(),
        "pred_dist": p_dist.tolist(),
    }

print("\n=== Evaluation results ===")
eval_rows = []
for var in ["h5103", "h5104", "h5105"]:
    res = evaluate_var(preds[f"{var}_true"], preds[f"{var}_pred"], var)
    eval_rows.append(res)
    print(f"\n[{var}]  JSD={res['JSD']}  Acc={res['Accuracy']}  "
          f"MAE={res['MAE']}  Spearman={res['Spearman_rho']}")
    print(f"  True dist: {[f'{v:.3f}' for v in res['true_dist']]}")
    print(f"  Pred dist: {[f'{v:.3f}' for v in res['pred_dist']]}")

eval_df = pd.DataFrame([{k: v for k, v in r.items() if k not in ("true_dist","pred_dist")}
                         for r in eval_rows])
eval_df.to_csv(f"{OUT}/table_b3a_t1_eval.csv", index=False)
print(f"\nSaved eval table -> outputs/2B/LLM/table_b3a_t1_eval.csv")

# -- 7. Visualization: distribution comparison --------------------------------
BLUE  = "#4878CF"
CORAL = "#D65F5F"
XLBLS = {
    "h5103": ["Far\nabove", "Slightly\nabove", "Balanced", "Slightly\nbelow", "Far\nbelow"],
    "h5104": ["Increased\na lot", "Increased\na little", "Unchanged", "Decreased\na little", "Decreased\na lot"],
    "h5105": ["Increased\na lot", "Increased\na little", "Unchanged", "Decreased\na little", "Decreased\na lot"],
}
TITLES = {
    "h5103": "H5103 Income-Expenditure Balance",
    "h5104": "H5104 Income Change (vs 2016)",
    "h5105": "H5105 Consumption Change (vs 2016)",
}

fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
fig.suptitle(f"B3a Task 1: Distribution Comparison (True vs LLM, N=200)\nModel: {MODEL_NAME}",
             fontsize=11, y=1.02)

x = np.arange(5)
w = 0.35
for ax, res in zip(axes, eval_rows):
    var = res["variable"]
    ax.bar(x - w/2, np.array(res["true_dist"]) * 100, w,
           color=BLUE,  alpha=0.85, label="True distribution")
    ax.bar(x + w/2, np.array(res["pred_dist"]) * 100, w,
           color=CORAL, alpha=0.85, label="LLM prediction")
    ax.set_xticks(x)
    ax.set_xticklabels(XLBLS[var], fontsize=8)
    ax.set_ylabel("Share (%)")
    ax.set_title(
        f"{TITLES[var]}\nJSD={res['JSD']}  Acc={res['Accuracy']}  "
        f"MAE={res['MAE']}  rho={res['Spearman_rho']}",
        fontsize=9, pad=6
    )
    ax.legend(fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)

plt.tight_layout()
plt.savefig(f"{OUT}/fig_b3a_t1_dist.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved figure -> outputs/2B/LLM/fig_b3a_t1_dist.png")
print("\nTask 1 complete.")
