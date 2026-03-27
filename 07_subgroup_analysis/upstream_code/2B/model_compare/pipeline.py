"""
2B Full pipeline for model comparison.

Usage:
    python pipeline.py --model gemini-3-flash-preview --lang en
    python pipeline.py --model deepseek-chat --lang cn

Tasks:
    Task 1 : Perception variables  (h5103, h5104, h5105) -- 3 independent surveys
    Task 2 : Consumption structure (5 categories)
    Task 3 : Mechanism test        (h5105 | true h5104)
    Task 4 : Full comparison summary vs B1/B2

Input  : outputs/2B/LLM/b3a_sample_200.csv   (fixed N=200 sample)
Output : outputs/2B/model_compare/{model_slug}/
"""

import argparse, os, re, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Patch
from scipy.spatial.distance import jensenshannon
from scipy.stats import spearmanr, chisquare
warnings.filterwarnings("ignore")

from edsl import QuestionMultipleChoice, QuestionNumerical, Survey, Agent, AgentList, Model

# ── CLI ──────────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument("--model", required=True)
parser.add_argument("--lang",  required=True, choices=["en", "cn"])
args = parser.parse_args()

MODEL_NAME = args.model
LANG       = args.lang

BASE       = "/Users/zousirui/Desktop/Berkeley/暑研/LLM-Calibrate"
SAMPLE_CSV = f"{BASE}/outputs/2B/LLM/b3a_sample_200.csv"
B12_CSV    = f"{BASE}/outputs/2B/table_2b4_baseline_comparison.csv"

slug = MODEL_NAME.replace("/", "-").replace(":", "-") + f"_{LANG}"
OUT  = f"{BASE}/outputs/2B/model_compare/{slug}"
os.makedirs(OUT, exist_ok=True)

print(f"\n{'='*60}")
print(f"Model : {MODEL_NAME}")
print(f"Lang  : {LANG}")
print(f"Output: {OUT}")
print(f"{'='*60}\n")

# ── Encoding maps ─────────────────────────────────────────────────────────────
SEX_MAP_EN   = {1: "Male", 2: "Female"}
EDU_MAP_EN   = {1: "No formal education", 2: "Primary school", 3: "Middle school",
                4: "High school/vocational", 5: "Junior college", 6: "Bachelor",
                7: "Master", 8: "PhD", 9: "Other"}
RURAL_MAP_EN = {0: "Urban", 1: "Rural"}
REGION_MAP_EN= {1: "Eastern China", 2: "Central China", 3: "Western China", 4: "Northeast China"}
CITY_MAP_EN  = {1: "Tier-1 city", 2: "Tier-2 city", 3: "Tier-3 or below"}
H3104_MAP_EN = {1: "High risk high return", 2: "Slightly above average risk",
                3: "Average risk", 4: "Slightly below average risk",
                5: "Low risk no loss", 6: "No risk at all"}
H5104_MAP_EN = {1: "increased a lot", 2: "increased a little",
                3: "basically unchanged", 4: "decreased a little", 5: "decreased a lot"}

SEX_MAP_CN   = {1: "男", 2: "女"}
EDU_MAP_CN   = {1: "没有受过教育", 2: "小学", 3: "初中", 4: "高中/职高",
                5: "大专", 6: "本科", 7: "硕士", 8: "博士", 9: "其他"}
RURAL_MAP_CN = {0: "城镇", 1: "农村"}
REGION_MAP_CN= {1: "东部地区", 2: "中部地区", 3: "西部地区", 4: "东北地区"}
CITY_MAP_CN  = {1: "一线城市", 2: "二线城市", 3: "三线及以下城市"}
H3104_MAP_CN = {1: "高风险高回报", 2: "略高于平均风险", 3: "平均风险",
                4: "略低于平均风险", 5: "低风险不亏本", 6: "不愿承担任何风险"}
H5104_MAP_CN = {1: "增加了很多", 2: "增加了一点", 3: "基本没变化",
                4: "减少了一点", 5: "减少了很多"}

if LANG == "en":
    SEX_MAP, EDU_MAP, RURAL_MAP   = SEX_MAP_EN, EDU_MAP_EN, RURAL_MAP_EN
    REGION_MAP, CITY_MAP, H3104_MAP = REGION_MAP_EN, CITY_MAP_EN, H3104_MAP_EN
    H5104_MAP_T3 = H5104_MAP_EN

    AGENT_INSTR_T1 = (
        "You are the head of a Chinese household. "
        "Based on your personal and household background, answer survey questions "
        "about your household's financial situation. "
        "Reply with the option number and text only "
        "(e.g. '3. Income and expenditure roughly balance'), no explanation needed."
    )
    AGENT_INSTR_T2 = (
        "You are the head of a Chinese household. "
        "Based on your household background, answer survey questions about "
        "your household's consumption allocation. "
        "Reply with a single number only, no explanation."
    )
    AGENT_INSTR_T3 = (
        "You are the head of a Chinese household. "
        "You are answering a household finance survey. "
        "Your household's total income last year (2018) compared to 2016 has "
        "{income_change_vs_2016}. "
        "Based on your household background, answer the following question. "
        "Reply with the option number only, no explanation."
    )

    H5103_OPTIONS = ["1. Income far exceeds expenditure",
                     "2. Income slightly exceeds expenditure",
                     "3. Income and expenditure roughly balance",
                     "4. Income slightly below expenditure",
                     "5. Income far below expenditure"]
    H5104_OPTIONS = ["1. Increased a lot", "2. Increased a little",
                     "3. Basically unchanged", "4. Decreased a little", "5. Decreased a lot"]
    H5105_OPTIONS = H5104_OPTIONS.copy()

    CON_CATS_EN   = {"food_pct": "food and beverages",
                     "resident_pct": "housing (rent/mortgage/utilities)",
                     "travel_pct": "transportation and communication",
                     "educ_pct": "education and entertainment",
                     "medical_pct": "healthcare and medical"}
    CON_CATS = CON_CATS_EN

else:  # cn
    SEX_MAP, EDU_MAP, RURAL_MAP   = SEX_MAP_CN, EDU_MAP_CN, RURAL_MAP_CN
    REGION_MAP, CITY_MAP, H3104_MAP = REGION_MAP_CN, CITY_MAP_CN, H3104_MAP_CN
    H5104_MAP_T3 = H5104_MAP_CN

    AGENT_INSTR_T1 = (
        "你是一位中国家庭的户主。"
        "请根据你的个人和家庭背景，回答以下关于家庭财务状况的调查问题。"
        '只需回答选项编号和选项内容（例如"3. 收支基本平衡"），无需解释。'
    )
    AGENT_INSTR_T2 = (
        "你是一位中国家庭的户主。"
        "请根据你的家庭背景，回答以下关于家庭消费分配的调查问题。"
        "只需回答一个数字，无需解释。"
    )
    AGENT_INSTR_T3 = (
        "你是一位中国家庭的户主，正在接受家庭财务调查。"
        "你家去年（2018年）的总收入与2016年相比{income_change_vs_2016}。"
        "请根据你的家庭背景回答以下问题，只回答选项编号，无需解释。"
    )

    H5103_OPTIONS = ["1. 收入远远大于支出", "2. 收入略高于支出",
                     "3. 收支基本平衡", "4. 收入略低于支出", "5. 收入远远低于支出"]
    H5104_OPTIONS = ["1. 增加了很多", "2. 增加了一点",
                     "3. 基本没变化", "4. 减少了一点", "5. 减少了很多"]
    H5105_OPTIONS = H5104_OPTIONS.copy()

    CON_CATS = {"food_pct": "食品和饮料",
                "resident_pct": "居住（房租/房贷/水电）",
                "travel_pct": "交通和通信",
                "educ_pct": "教育和文娱",
                "medical_pct": "医疗保健"}

# ── Load data ─────────────────────────────────────────────────────────────────
print("Loading sample and full dataset...")
sample      = pd.read_csv(SAMPLE_CSV)
df_full     = pd.read_csv(f"{BASE}/Data-panel/master_panel.csv")
income_vals = df_full["total_income_19"].dropna().values
print(f"  Sample: {len(sample)} households")

def income_percentile(x):
    return int(np.round(np.mean(income_vals <= x) * 100))

CATS = [1, 2, 3, 4, 5]

# ── Helper: parse integer 1-5 from LLM answer ────────────────────────────────
def parse_answer(series):
    def _p(val):
        if pd.isna(val): return np.nan
        m = re.search(r"([1-5])", str(val))
        return int(m.group(1)) if m else np.nan
    return series.apply(_p)

def extract_pred(df_raw, q_name):
    col = f"answer.{q_name}"
    if col not in df_raw.columns:
        cands = [c for c in df_raw.columns if q_name in c and "answer" in c]
        col = cands[0] if cands else None
    if col is None:
        raise ValueError(f"Cannot find answer column for {q_name}. Cols: {df_raw.columns.tolist()}")
    return parse_answer(df_raw[col])

def sort_raw(df_raw):
    if "agent.agent_index" in df_raw.columns:
        df_raw = df_raw.sort_values("agent.agent_index").reset_index(drop=True)
    return df_raw

def run_survey(question, agents, model, save_path):
    results = Survey([question]).by(agents).by(model).run()
    df_raw  = sort_raw(results.to_pandas())
    df_raw.to_csv(save_path, index=False)
    return df_raw

# ── Eval helpers ──────────────────────────────────────────────────────────────
def evaluate_var(true_s, pred_s, name):
    mask = pred_s.notna() & true_s.notna()
    t = true_s[mask].astype(int)
    p = pred_s[mask].astype(int)
    t_dist = t.value_counts(normalize=True).reindex(CATS, fill_value=0).values
    p_dist = p.value_counts(normalize=True).reindex(CATS, fill_value=0).values
    return {
        "variable": name, "n_valid": int(mask.sum()),
        "JSD":          round(jensenshannon(t_dist, p_dist, base=2), 4),
        "Accuracy":     round((t == p).mean(), 4),
        "MAE":          round((t - p).abs().mean(), 4),
        "Spearman_rho": round(spearmanr(t, p).statistic, 4),
        "true_dist": t_dist.tolist(),
        "pred_dist": p_dist.tolist(),
    }

# ═══════════════════════════════════════════════════════════════════
# TASK 1: Perception variable prediction
# ═══════════════════════════════════════════════════════════════════
print("\n=== TASK 1: Perception variables ===")

def build_traits_t1(row):
    pct = income_percentile(row["total_income_19"])
    if LANG == "en":
        pct_str = f"Top {100-pct}% nationally" if pct >= 50 else f"Bottom {pct}% nationally"
    else:
        pct_str = f"全国前{100-pct}%" if pct >= 50 else f"全国后{pct}%"
    return {
        "gender":                   SEX_MAP.get(int(row["sex_19"]), "Unknown"),
        "age":                      int(row["age_19"]),
        "education":                EDU_MAP.get(int(row["edu_19"]), "Other"),
        "residence_type":           RURAL_MAP.get(int(row["rural"]), "Unknown"),
        "province":                 str(row["prov"]),
        "region":                   REGION_MAP.get(int(row["region"]), "Unknown"),
        "city_tier":                CITY_MAP.get(int(row["city_level"]), "Unknown"),
        "annual_income_CNY":        int(row["total_income_19"]),
        "income_national_pct":      pct_str,
        "total_assets_CNY":         int(row["total_asset_19"]),
        "total_debt_CNY":           int(row["total_debt_19"]),
        "has_debt":                 ("Yes" if LANG == "en" else "有") if row["total_debt_19"] > 0 else ("No" if LANG == "en" else "无"),
        "risk_preference":          H3104_MAP.get(int(row["h3104"]), "Unknown"),
        "financial_attention_1to5": int(row["h3101"]),
    }

agents_t1 = AgentList([Agent(traits=build_traits_t1(r), instruction=AGENT_INSTR_T1)
                        for _, r in sample.iterrows()])
model_obj  = Model(MODEL_NAME)

q_h5103 = QuestionMultipleChoice(
    question_name="h5103_pred",
    question_text=("[CHFS Survey H5103] Overall, how was your household's income-expenditure balance last year (2018)?"
                   if LANG == "en" else
                   "【CHFS问卷H5103】去年（2018年），您家总体的收支状况如何？"),
    question_options=H5103_OPTIONS,
)
q_h5104 = QuestionMultipleChoice(
    question_name="h5104_pred",
    question_text=("Compared to 2016, how did your household's total income change last year (2018)?"
                   if LANG == "en" else
                   "与2016年相比，您家去年（2018年）总收入状况如何？"),
    question_options=H5104_OPTIONS,
)
q_h5105 = QuestionMultipleChoice(
    question_name="h5105_pred",
    question_text=("Compared to 2016, how did your household's total consumption expenditure change last year (2018)?"
                   if LANG == "en" else
                   "与2016年相比，您家去年（2018年）总消费支出状况如何？"),
    question_options=H5105_OPTIONS,
)

raw_h5103 = run_survey(q_h5103, agents_t1, model_obj, f"{OUT}/t1_raw_h5103.csv")
raw_h5104 = run_survey(q_h5104, agents_t1, model_obj, f"{OUT}/t1_raw_h5104.csv")
raw_h5105 = run_survey(q_h5105, agents_t1, model_obj, f"{OUT}/t1_raw_h5105.csv")

pred_h5103 = extract_pred(raw_h5103, "h5103_pred")
pred_h5104 = extract_pred(raw_h5104, "h5104_pred")
pred_h5105 = extract_pred(raw_h5105, "h5105_pred")

t1_preds = pd.DataFrame({
    "hhid":       sample["hhid"].values,
    "h5103_true": sample["h5103"].values,  "h5103_pred": pred_h5103.values,
    "h5104_true": sample["h5104"].values,  "h5104_pred": pred_h5104.values,
    "h5105_true": sample["h5105"].values,  "h5105_pred": pred_h5105.values,
})
t1_preds.to_csv(f"{OUT}/t1_predictions.csv", index=False)
print(f"  Missing: h5103={pred_h5103.isna().sum()} h5104={pred_h5104.isna().sum()} h5105={pred_h5105.isna().sum()}")

t1_eval_rows = []
for var in ["h5103", "h5104", "h5105"]:
    res = evaluate_var(t1_preds[f"{var}_true"], t1_preds[f"{var}_pred"], var)
    t1_eval_rows.append(res)
    print(f"  [{var}] JSD={res['JSD']}  Acc={res['Accuracy']}  MAE={res['MAE']}  Spearman={res['Spearman_rho']}")

t1_eval_df = pd.DataFrame([{k: v for k, v in r.items() if k not in ("true_dist","pred_dist")}
                             for r in t1_eval_rows])
t1_eval_df.to_csv(f"{OUT}/table_t1_eval.csv", index=False)

# ═══════════════════════════════════════════════════════════════════
# TASK 2: Consumption structure
# ═══════════════════════════════════════════════════════════════════
print("\n=== TASK 2: Consumption structure ===")
CON_COLS = ["food_con", "resident_con", "travel_con", "educ_con", "medical_con"]
samp2    = sample[sample["total_consump_19"] > 0].reset_index(drop=True)

def build_traits_t2(row):
    pct = income_percentile(row["total_income_19"])
    if LANG == "en":
        pct_str = f"Top {100-pct}% nationally" if pct >= 50 else f"Bottom {pct}% nationally"
    else:
        pct_str = f"全国前{100-pct}%" if pct >= 50 else f"全国后{pct}%"
    return {
        "gender":               SEX_MAP.get(int(row["sex_19"]), "Unknown"),
        "age":                  int(row["age_19"]),
        "education":            EDU_MAP.get(int(row["edu_19"]), "Other"),
        "residence_type":       RURAL_MAP.get(int(row["rural"]), "Unknown"),
        "province":             str(row["prov"]),
        "region":               REGION_MAP.get(int(row["region"]), "Unknown"),
        "city_tier":            CITY_MAP.get(int(row["city_level"]), "Unknown"),
        "annual_income_CNY":    int(row["total_income_19"]),
        "income_national_pct":  pct_str,
        "total_assets_CNY":     int(row["total_asset_19"]),
        "total_debt_CNY":       int(row["total_debt_19"]),
        "has_debt":             ("Yes" if LANG == "en" else "有") if row["total_debt_19"] > 0 else ("No" if LANG == "en" else "无"),
        "risk_preference":      H3104_MAP.get(int(row["h3104"]), "Unknown"),
        "financial_attention_1to5": int(row["h3101"]),
        "annual_consumption_CNY": int(row["total_consump_19"]),
    }

agents_t2 = AgentList([Agent(traits=build_traits_t2(r), instruction=AGENT_INSTR_T2)
                        for _, r in samp2.iterrows()])

def make_con_q(name, cat_text):
    if LANG == "en":
        txt = (f"Your household's total annual consumption is {{annual_consumption_CNY}} CNY. "
               f"What percentage (%) of your total consumption is spent on {cat_text}? "
               f"Reply with a number between 0 and 100.")
    else:
        txt = (f"你家年总消费支出为{{annual_consumption_CNY}}元。"
               f"你家总消费中，用于{cat_text}的比例是多少（%）？"
               f"请直接回答一个0到100之间的数字。")
    return QuestionNumerical(question_name=name, question_text=txt, min_value=0, max_value=100)

questions_t2 = [make_con_q(name, cat) for name, cat in CON_CATS.items()]
survey_t2    = Survey(questions_t2)
results_t2   = survey_t2.by(agents_t2).by(model_obj).run()
df_t2_raw    = sort_raw(results_t2.to_pandas())
df_t2_raw.to_csv(f"{OUT}/t2_raw.csv", index=False)

def get_num_col(df, qname):
    col = f"answer.{qname}"
    if col in df.columns:
        return pd.to_numeric(df[col], errors="coerce")
    cands = [c for c in df.columns if qname in c]
    return pd.to_numeric(df[cands[0]], errors="coerce") if cands else pd.Series(np.nan, index=df.index)

pred_df = pd.DataFrame({name: get_num_col(df_t2_raw, name) for name in CON_CATS.keys()})
pred_sum_raw = pred_df.sum(axis=1)
scale = pred_sum_raw.clip(lower=100).replace(0, np.nan) / 100
for c in pred_df.columns:
    pred_df[c] = pred_df[c] / scale
pred_df["other_pred"] = np.maximum(
    100 - pred_df[list(CON_CATS.keys())].sum(axis=1), 0)
pred_df.columns = [c.replace("_pct", "_pred") if c != "other_pred" else c
                   for c in pred_df.columns]

for c in CON_COLS:
    samp2[c + "_true_pct"] = samp2[c] / samp2["total_consump_19"] * 100
samp2["other_true_pct"] = np.maximum(
    100 - samp2[[c + "_true_pct" for c in CON_COLS]].sum(axis=1), 0)
true_pct_df = samp2[[c + "_true_pct" for c in CON_COLS] + ["other_true_pct"]].reset_index(drop=True)
true_pct_df.columns = [c.replace("_con_true_pct", "_true_pct") for c in true_pct_df.columns]

result_t2 = pd.concat([
    samp2[["hhid","total_income_19","total_consump_19"]].reset_index(drop=True),
    true_pct_df, pred_df.reset_index(drop=True)
], axis=1)
result_t2.to_csv(f"{OUT}/t2_consumption.csv", index=False)

CAT_DISPLAY = {"food": "Food", "resident": "Housing", "travel": "Transport & Comm.",
               "educ": "Education & Ent.", "medical": "Healthcare", "other": "Other"}
t2_eval_rows = []
for key, cat_name in CAT_DISPLAY.items():
    pred_col = f"{key}_pred" if key != "other" else "other_pred"
    mask = result_t2[f"{key}_true_pct"].notna() & result_t2[pred_col].notna()
    t = result_t2.loc[mask, f"{key}_true_pct"].values
    p = result_t2.loc[mask, pred_col].values
    mae = np.abs(t - p).mean()
    bins = np.linspace(0, 100, 21)
    th, _ = np.histogram(t, bins=bins, density=True)
    ph, _ = np.histogram(p, bins=bins, density=True)
    th = th / th.sum() if th.sum() > 0 else th
    ph = ph / ph.sum() if ph.sum() > 0 else ph
    jsd = jensenshannon(th + 1e-9, ph + 1e-9, base=2)
    t2_eval_rows.append({"category": cat_name, "true_mean_pct": round(t.mean(),2),
                          "pred_mean_pct": round(p.mean(),2),
                          "MAE_ppt": round(mae,3), "JSD": round(jsd,4)})
    print(f"  {cat_name:<22}  true={t.mean():.1f}%  llm={p.mean():.1f}%  MAE={mae:.2f}  JSD={jsd:.3f}")

pd.DataFrame(t2_eval_rows).to_csv(f"{OUT}/table_t2_eval.csv", index=False)

result_t2["income_q"] = pd.qcut(result_t2["total_income_19"], 5,
                                  labels=["Q1\n(lowest)","Q2","Q3","Q4","Q5\n(highest)"])
engel = result_t2.groupby("income_q", observed=True).agg(
    true_food_pct=("food_true_pct","mean"), pred_food_pct=("food_pred","mean")).reset_index()
engel.to_csv(f"{OUT}/table_t2_engel.csv", index=False)

# ═══════════════════════════════════════════════════════════════════
# TASK 3: Mechanism test
# ═══════════════════════════════════════════════════════════════════
print("\n=== TASK 3: Mechanism test ===")

def build_traits_t3(row):
    pct = income_percentile(row["total_income_19"])
    if LANG == "en":
        pct_str = f"Top {100-pct}%" if pct >= 50 else f"Bottom {pct}%"
    else:
        pct_str = f"全国前{100-pct}%" if pct >= 50 else f"全国后{pct}%"
    h5104_val = int(row["h5104"])
    inc_chg   = H5104_MAP_T3.get(h5104_val, "unknown")
    return {
        "gender":                   SEX_MAP.get(int(row["sex_19"]), "Unknown"),
        "age":                      int(row["age_19"]),
        "education":                EDU_MAP.get(int(row["edu_19"]), "Other"),
        "residence_type":           RURAL_MAP.get(int(row["rural"]), "Unknown"),
        "province":                 str(row["prov"]),
        "region":                   REGION_MAP.get(int(row["region"]), "Unknown"),
        "city_tier":                CITY_MAP.get(int(row["city_level"]), "Unknown"),
        "annual_income_CNY":        int(row["total_income_19"]),
        "income_national_pct":      pct_str,
        "total_assets_CNY":         int(row["total_asset_19"]),
        "total_debt_CNY":           int(row["total_debt_19"]),
        "has_debt":                 ("Yes" if LANG == "en" else "有") if row["total_debt_19"] > 0 else ("No" if LANG == "en" else "无"),
        "risk_preference":          H3104_MAP.get(int(row["h3104"]), "Unknown"),
        "financial_attention_1to5": int(row["h3101"]),
        "income_change_vs_2016":    inc_chg,
    }

agents_t3 = AgentList([
    Agent(traits=build_traits_t3(r),
          instruction=AGENT_INSTR_T3.format(
              income_change_vs_2016=H5104_MAP_T3.get(int(r["h5104"]), "unknown")))
    for _, r in sample.iterrows()
])

q_h5105_t3 = QuestionMultipleChoice(
    question_name="h5105_t3",
    question_text=("Compared to 2016, how did your household's total consumption expenditure change last year (2018)?"
                   if LANG == "en" else
                   "与2016年相比，您家去年（2018年）总消费支出状况如何？"),
    question_options=H5105_OPTIONS,
)

raw_t3   = run_survey(q_h5105_t3, agents_t3, model_obj, f"{OUT}/t3_raw.csv")
pred_t3  = extract_pred(raw_t3, "h5105_t3")
print(f"  Missing: {pred_t3.isna().sum()}")

t3_preds = pd.DataFrame({
    "hhid":       sample["hhid"].values,
    "h5104_true": sample["h5104"].values,
    "h5105_true": sample["h5105"].values,
    "h5105_t1":   t1_preds["h5105_pred"].values,
    "h5105_t3":   pred_t3.values,
})
t3_preds.to_csv(f"{OUT}/t3_predictions.csv", index=False)

def eval_metrics(true_s, pred_s, tag):
    mask = pred_s.notna() & true_s.notna()
    t, p = true_s[mask].astype(int), pred_s[mask].astype(int)
    td = t.value_counts(normalize=True).reindex(CATS, fill_value=0).values
    pd_ = p.value_counts(normalize=True).reindex(CATS, fill_value=0).values
    return {"tag": tag, "n": int(mask.sum()),
            "JSD":      round(jensenshannon(td, pd_, base=2), 4),
            "Accuracy": round((t == p).mean(), 4),
            "MAE":      round((t - p).abs().mean(), 4),
            "Spearman": round(spearmanr(t, p).statistic, 4)}

m_t1 = eval_metrics(t3_preds["h5105_true"], t3_preds["h5105_t1"], "Task1 (no income info)")
m_t3 = eval_metrics(t3_preds["h5105_true"], t3_preds["h5105_t3"], "Task3 (income known)")
delta = {"tag": "Delta (T3 - T1, improvement)", "n": m_t3["n"],
         "JSD":      round(m_t1["JSD"] - m_t3["JSD"], 4),
         "Accuracy": round(m_t3["Accuracy"] - m_t1["Accuracy"], 4),
         "MAE":      round(m_t1["MAE"] - m_t3["MAE"], 4),
         "Spearman": round(m_t3["Spearman"] - m_t1["Spearman"], 4)}
pd.DataFrame([m_t1, m_t3, delta]).to_csv(f"{OUT}/table_t3_eval.csv", index=False)

print(f"  Task1: JSD={m_t1['JSD']}  Acc={m_t1['Accuracy']}  Spearman={m_t1['Spearman']}")
print(f"  Task3: JSD={m_t3['JSD']}  Acc={m_t3['Accuracy']}  Spearman={m_t3['Spearman']}")
print(f"  Delta: dJSD={delta['JSD']:+.4f}  dAcc={delta['Accuracy']:+.4f}  dSpearman={delta['Spearman']:+.4f}")

# ═══════════════════════════════════════════════════════════════════
# TASK 4: Full comparison summary
# ═══════════════════════════════════════════════════════════════════
print("\n=== TASK 4: Full comparison ===")

b12 = pd.read_csv(B12_CSV)
rows = []
for var in ["h5103", "h5104", "h5105"]:
    r12  = b12[b12["Target"] == var].iloc[0]
    rt1  = t1_eval_df[t1_eval_df["variable"] == var].iloc[0]
    row  = {
        "Variable": var,
        "B1_N": int(r12["N_test"]), "B1_Acc": r12["B1_accuracy"], "B1_JSD": r12["B1_JSD"],
        "B2_N": int(r12["N_test"]), "B2_Acc": r12["B2_accuracy"], "B2_JSD": r12["B2_JSD"],
        "LLM_T1_N": int(rt1["n_valid"]), "LLM_T1_Acc": rt1["Accuracy"], "LLM_T1_JSD": rt1["JSD"],
        "LLM_T1_MAE": rt1["MAE"], "LLM_T1_Spearman": rt1["Spearman_rho"],
    }
    if var == "h5105":
        row.update({"LLM_T3_N": m_t3["n"], "LLM_T3_Acc": m_t3["Accuracy"],
                    "LLM_T3_JSD": m_t3["JSD"], "LLM_T3_MAE": m_t3["MAE"],
                    "LLM_T3_Spearman": m_t3["Spearman"]})
    rows.append(row)

df_compare = pd.DataFrame(rows)
df_compare.to_csv(f"{OUT}/table_full_compare.csv", index=False)

print(f"\n{'variable':<8} {'tier':<20} {'N':>7}  {'Accuracy':>9}  {'JSD':>8}")
print("-"*58)
for _, r in df_compare.iterrows():
    v = r["Variable"]
    print(f"{v:<8} {'B1 Ordered Logit':<20} {r['B1_N']:>7}  {r['B1_Acc']:>9.4f}  {r['B1_JSD']:>8.4f}")
    print(f"{'':8} {'B2 XGBoost':<20} {r['B2_N']:>7}  {r['B2_Acc']:>9.4f}  {r['B2_JSD']:>8.4f}")
    print(f"{'':8} {f'LLM T1 [{MODEL_NAME}]':<20} {r['LLM_T1_N']:>7}  {r['LLM_T1_Acc']:>9.4f}  {r['LLM_T1_JSD']:>8.4f}")
    if "LLM_T3_Acc" in r and pd.notna(r.get("LLM_T3_Acc")):
        print(f"{'':8} {'LLM T3 (+income)':<20} {r['LLM_T3_N']:>7}  {r['LLM_T3_Acc']:>9.4f}  {r['LLM_T3_JSD']:>8.4f}")
    print()

print(f"\nAll outputs saved to: {OUT}")
print(f"Pipeline complete: {MODEL_NAME} [{LANG}]")
