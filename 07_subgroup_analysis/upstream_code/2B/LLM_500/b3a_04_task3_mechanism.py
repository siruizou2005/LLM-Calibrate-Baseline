"""
B3a Task 3: Mechanism strength test (income change -> consumption change)
Model: gemini-3-flash-preview (via edsl)
Input:  demographics + h5104 true value (explicitly disclosed)
Output: h5105 prediction

Evaluation:
  - 5x5 conditional distribution matrix P(h5105|h5104): LLM vs true
  - Comparison with Task1 h5105 prediction (quantifying improvement from disclosing income)

Output files:
  outputs/2B/LLM/b3a_t3_raw.csv               -- edsl raw results
  outputs/2B/LLM/b3a_t3_predictions.csv       -- per household: h5104 true + h5105 true + h5105 pred
  outputs/2B/LLM/table_b3a_t3_eval.csv        -- summary metrics + Task1 comparison
  outputs/2B/LLM/table_b3a_t3_matrix_true.csv -- true 5x5 conditional matrix
  outputs/2B/LLM/table_b3a_t3_matrix_llm.csv  -- LLM 5x5 conditional matrix
  outputs/2B/LLM/fig_b3a_t3.png               -- conditional matrix heatmaps + improvement comparison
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
H5104_MAP  = {1: "increased a lot", 2: "increased a little",
              3: "basically unchanged", 4: "decreased a little", 5: "decreased a lot"}

H5105_OPTIONS = [
    "1. Increased a lot",
    "2. Increased a little",
    "3. Basically unchanged",
    "4. Decreased a little",
    "5. Decreased a lot",
]

# -- 1. Load data -------------------------------------------------------------
print("Loading data...")
sample      = pd.read_csv(f"{OUT}/b3a_sample_500.csv")
t1_preds    = pd.read_csv(f"{OUT}/b3a_t1_predictions.csv")   # Task1 h5105 predictions
df_full     = pd.read_csv(f"{BASE}/Data-panel/master_panel.csv")
income_vals = df_full["total_income_19"].dropna().values

def income_percentile(x):
    return int(np.round(np.mean(income_vals <= x) * 100))

# -- 2. Build agents (Task1 traits plus h5104 true value) ---------------------
AGENT_INSTRUCTION = (
    "You are the head of a Chinese household. "
    "You are answering a household finance survey. "
    "Your household's total income last year (2018) compared to 2016 has {income_change_vs_2016}. "
    "Based on your household background, answer the following question. "
    "Reply with the option number only, no explanation."
)

def build_traits(row):
    pct = income_percentile(row["total_income_19"])
    h5104_val = int(row["h5104"])
    return {
        "gender":                   SEX_MAP.get(int(row["sex_19"]), "Unknown"),
        "age":                      int(row["age_19"]),
        "education":                EDU_MAP.get(int(row["edu_19"]), "Other"),
        "residence_type":           RURAL_MAP.get(int(row["rural"]), "Unknown"),
        "province":                 str(row["prov"]),
        "region":                   REGION_MAP.get(int(row["region"]), "Unknown"),
        "city_tier":                CITY_MAP.get(int(row["city_level"]), "Unknown"),
        "annual_income_CNY":        int(row["total_income_19"]),
        "income_national_pct":      f"Top {100-pct}%" if pct >= 50 else f"Bottom {pct}%",
        "total_assets_CNY":         int(row["total_asset_19"]),
        "total_debt_CNY":           int(row["total_debt_19"]),
        "has_debt":                 "Yes" if row["total_debt_19"] > 0 else "No",
        "risk_preference":          H3104_MAP.get(int(row["h3104"]), "Unknown"),
        "financial_attention_1to5": int(row["h3101"]),
        # Key: h5104 true value (disclosed to the agent)
        "income_change_vs_2016":    H5104_MAP.get(h5104_val, "unknown"),
    }

print("Building agents with h5104 truth...")
# Render AGENT_INSTRUCTION per agent to substitute the {income_change_vs_2016} placeholder
agents = AgentList([
    Agent(
        traits=build_traits(r),
        instruction=AGENT_INSTRUCTION.format(
            income_change_vs_2016=H5104_MAP.get(int(r["h5104"]), "unknown")
        )
    )
    for _, r in sample.iterrows()
])

# -- 3. Question: H5105 (same as Task1 but agent now knows h5104) -------------
q_h5105_t3 = QuestionMultipleChoice(
    question_name="h5105_t3",
    question_text=(
        "[CHFS Survey H5105] "
        "Compared to 2016, how did your household's total consumption expenditure change last year (2018)?"
    ),
    question_options=H5105_OPTIONS,
)

model = Model(MODEL_NAME)

# -- 4. Run survey ------------------------------------------------------------
print("\nRunning Task 3 survey (1 question x 200 agents)...")
results = Survey([q_h5105_t3]).by(agents).by(model).run()
df_raw  = results.to_pandas()
# Sort by agent_index to guarantee alignment with sample row order
if "agent.agent_index" in df_raw.columns:
    df_raw = df_raw.sort_values("agent.agent_index").reset_index(drop=True)
df_raw.to_csv(f"{OUT}/b3a_t3_raw.csv", index=False)
print("  Saved raw results")

# -- 5. Extract predictions ---------------------------------------------------
def parse_answer(series):
    def _p(val):
        if pd.isna(val): return np.nan
        m = re.match(r"^\s*([1-5])", str(val))
        return int(m.group(1)) if m else np.nan
    return series.apply(_p)

col = "answer.h5105_t3"
if col not in df_raw.columns:
    col = [c for c in df_raw.columns if "h5105_t3" in c][0]

pred_t3 = parse_answer(df_raw[col])

preds = pd.DataFrame({
    "hhid":        sample["hhid"].values,
    "h5104_true":  sample["h5104"].values,
    "h5105_true":  sample["h5105"].values,
    "h5105_t1":    t1_preds["h5105_pred"].values,  # Task1: income unknown
    "h5105_t3":    pred_t3.values,                  # Task3: income known
})
preds.to_csv(f"{OUT}/b3a_t3_predictions.csv", index=False)
missing = preds["h5105_t3"].isna().sum()
print(f"  Missing predictions: {missing}")

# -- 6. Evaluation: overall metrics + comparison with Task1 -------------------
CATS = [1, 2, 3, 4, 5]

def eval_metrics(true_s, pred_s, tag):
    mask = pred_s.notna() & true_s.notna()
    t, p = true_s[mask].astype(int), pred_s[mask].astype(int)
    t_dist = t.value_counts(normalize=True).reindex(CATS, fill_value=0).values
    p_dist = p.value_counts(normalize=True).reindex(CATS, fill_value=0).values
    return {
        "tag": tag, "n": int(mask.sum()),
        "JSD":      round(jensenshannon(t_dist, p_dist, base=2), 4),
        "Accuracy": round((t == p).mean(), 4),
        "MAE":      round((t - p).abs().mean(), 4),
        "Spearman": round(spearmanr(t, p).statistic, 4),
    }

m_t1 = eval_metrics(preds["h5105_true"], preds["h5105_t1"], "Task1 (no income info)")
m_t3 = eval_metrics(preds["h5105_true"], preds["h5105_t3"], "Task3 (income known)")

print("\n=== Task3 vs Task1: h5105 prediction comparison ===")
print(f"{'':30} {'JSD':>7}  {'Acc':>7}  {'MAE':>7}  {'Spearman':>9}")
for m in [m_t1, m_t3]:
    print(f"{m['tag']:<30} {m['JSD']:>7.4f}  {m['Accuracy']:>7.4f}  "
          f"{m['MAE']:>7.4f}  {m['Spearman']:>9.4f}")
delta = {
    "tag": "Delta (T3 - T1, improvement)",
    "JSD":      round(m_t1["JSD"] - m_t3["JSD"], 4),       # positive = T3 better
    "Accuracy": round(m_t3["Accuracy"] - m_t1["Accuracy"], 4),
    "MAE":      round(m_t1["MAE"] - m_t3["MAE"], 4),
    "Spearman": round(m_t3["Spearman"] - m_t1["Spearman"], 4),
}
print(f"\n{'Delta (T3 better = positive):':<30} "
      f"{delta['JSD']:>7.4f}  {delta['Accuracy']:>7.4f}  "
      f"{delta['MAE']:>7.4f}  {delta['Spearman']:>9.4f}")

pd.DataFrame([m_t1, m_t3, delta]).to_csv(f"{OUT}/table_b3a_t3_eval.csv", index=False)

# -- 7. 5x5 conditional distribution matrix -----------------------------------
def cond_matrix(df, true_col, pred_col):
    """Rows=h5104, cols=h5105 prediction, row-normalized (conditional probability)."""
    mat = pd.crosstab(df[true_col].astype(int), df[pred_col].astype(int),
                      dropna=False).reindex(index=CATS, columns=CATS, fill_value=0)
    row_sum = mat.sum(axis=1).replace(0, np.nan)
    return (mat.div(row_sum, axis=0) * 100).round(1)

df_valid = preds.dropna(subset=["h5104_true", "h5105_true", "h5105_t3"])
mat_true = cond_matrix(df_valid, "h5104_true", "h5105_true")
mat_llm  = cond_matrix(df_valid, "h5104_true", "h5105_t3")

mat_true.to_csv(f"{OUT}/table_b3a_t3_matrix_true.csv")
mat_llm.to_csv(f"{OUT}/table_b3a_t3_matrix_llm.csv")

print("\nTrue conditional distribution P(h5105 | h5104) (%):")
print(mat_true.to_string())
print("\nLLM conditional distribution P(h5105_hat | h5104) (%):")
print(mat_llm.to_string())

# Compute per-row JSD and weighted average
row_jsds = []
h5104_counts = df_valid["h5104_true"].value_counts()
for cat in CATS:
    if cat not in mat_true.index or cat not in mat_llm.index:
        continue
    t_row = (mat_true.loc[cat].values + 1e-9) / (mat_true.loc[cat].values + 1e-9).sum()
    p_row = (mat_llm.loc[cat].values  + 1e-9) / (mat_llm.loc[cat].values  + 1e-9).sum()
    jsd = jensenshannon(t_row, p_row, base=2)
    n   = int(h5104_counts.get(cat, 0))
    row_jsds.append((cat, jsd, n))
    print(f"  h5104={cat}: row JSD={jsd:.4f}  (n={n})")

total_n = sum(r[2] for r in row_jsds)
weighted_jsd = sum(r[1]*r[2] for r in row_jsds) / total_n if total_n > 0 else np.nan
print(f"\nWeighted average row JSD = {weighted_jsd:.4f}")

# -- 8. Visualization ---------------------------------------------------------
fig = plt.figure(figsize=(14, 10))
gs  = gridspec.GridSpec(2, 2, figure=fig, hspace=0.5, wspace=0.38)

TICK_LBL = ["+lot","+little","same","-little","-lot"]

def plot_heatmap(ax, mat, title):
    im = ax.imshow(mat.values, cmap="YlOrRd", vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(range(5)); ax.set_xticklabels(TICK_LBL, fontsize=8)
    ax.set_yticks(range(5)); ax.set_yticklabels(TICK_LBL, fontsize=8)
    ax.set_xlabel("h5105 (consumption change)", fontsize=8)
    ax.set_ylabel("h5104 (income change)", fontsize=8)
    ax.set_title(title, fontsize=9, pad=6)
    for i in range(5):
        for j in range(5):
            v = mat.values[i, j]
            ax.text(j, i, f"{v:.0f}%", ha="center", va="center",
                    fontsize=7.5, color="black" if v < 60 else "white")
    plt.colorbar(im, ax=ax, shrink=0.8)

ax1 = fig.add_subplot(gs[0, 0])
plot_heatmap(ax1, mat_true, "True P(h5105 | h5104) (%)")

ax2 = fig.add_subplot(gs[0, 1])
plot_heatmap(ax2, mat_llm, "LLM P(h5105 | h5104) (%) [Task3]")

# Difference matrix: LLM - True
ax3 = fig.add_subplot(gs[1, 0])
diff = mat_llm - mat_true
im3  = ax3.imshow(diff.values, cmap="RdBu_r", vmin=-60, vmax=60, aspect="auto")
ax3.set_xticks(range(5)); ax3.set_xticklabels(TICK_LBL, fontsize=8)
ax3.set_yticks(range(5)); ax3.set_yticklabels(TICK_LBL, fontsize=8)
ax3.set_xlabel("h5105", fontsize=8); ax3.set_ylabel("h5104", fontsize=8)
ax3.set_title("LLM - True (ppt difference)", fontsize=9, pad=6)
for i in range(5):
    for j in range(5):
        v = diff.values[i, j]
        ax3.text(j, i, f"{v:+.0f}", ha="center", va="center",
                 fontsize=7.5, color="black")
plt.colorbar(im3, ax=ax3, shrink=0.8)

# Task1 vs Task3 metric comparison
ax4 = fig.add_subplot(gs[1, 1])
metrics  = ["JSD", "Accuracy", "MAE"]
t1_vals  = [m_t1["JSD"], m_t1["Accuracy"], m_t1["MAE"]]
t3_vals  = [m_t3["JSD"], m_t3["Accuracy"], m_t3["MAE"]]
x = np.arange(len(metrics))
w = 0.35
ax4.bar(x - w/2, t1_vals, w, color="#4878CF", alpha=0.85, label="Task1 (no income)")
ax4.bar(x + w/2, t3_vals, w, color="#D65F5F", alpha=0.85, label="Task3 (income known)")
for xi, (v1, v3) in zip(x, zip(t1_vals, t3_vals)):
    ax4.text(xi-w/2, v1+0.005, f"{v1:.3f}", ha="center", va="bottom", fontsize=8)
    ax4.text(xi+w/2, v3+0.005, f"{v3:.3f}", ha="center", va="bottom", fontsize=8)
ax4.set_xticks(x); ax4.set_xticklabels(metrics)
ax4.set_title("h5105 Prediction: Task1 vs Task3", fontsize=9, pad=6)
ax4.legend(fontsize=8)
ax4.spines[["top","right"]].set_visible(False)

fig.suptitle(f"B3a Task3: Mechanism Strength Test  |  Model: {MODEL_NAME}", fontsize=11, y=1.01)
plt.savefig(f"{OUT}/fig_b3a_t3.png", dpi=150, bbox_inches="tight")
plt.close()
print(f"\nSaved: outputs/2B/LLM/fig_b3a_t3.png")
print("Task 3 complete.")
