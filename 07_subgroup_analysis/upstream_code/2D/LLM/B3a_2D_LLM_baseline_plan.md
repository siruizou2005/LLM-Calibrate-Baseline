# 2D B3a：LLM（无校准）冲击响应 Baseline 方案

> 对应 Roadmap 层级 **B3a**，聚焦 **Step 2D 机制检验**。
> 模型：`gemini-3-flash-preview`（via edsl）
> 数据：`Data-panel/master_panel_tracking.csv`（12,638 户追踪家庭）

---

## 0. 2D 与 2B 的本质区别

| 维度 | Step 2B（静态拟合）| Step 2D（机制检验）|
|------|------------------|------------------|
| 核心问题 | LLM 能否从人口统计预测截面感知分布？ | LLM 能否正确理解冲击如何改变家庭经济感知与消费结构？ |
| 样本 | 全截面（34,643 户）| 追踪家庭（12,638 户），仅含 treated + control |
| Prompt 新增 | 无 | **冲击类型 + 发生时间** |
| 评估核心 | 分布拟合（JSD） | **处理效应方向与量级**（Δ = 冲击组 - 控制组）|
| 与 B1/B2 对比 | JSD / Accuracy | 处理效应 Δ + 分组 JSD + 消费结构偏移 |

2D 的核心检验不是"预测分布有多准"，而是：
**当告知 LLM 某家庭遭遇特定冲击时，其预测出的感知变化方向和幅度，以及消费结构偏移，是否与真实数据中的冲击效应一致？**

---

## 1. 4 类冲击的真实效应（参照基准）

基于 CHFS 2019 追踪样本的真实均值对比（数字越大=感知越差）：

| 组别 | N | h5103 收支状况 | h5104 收入变化 | h5105 消费变化 |
|------|---|:-------------:|:-------------:|:-------------:|
| 控制组（严格无事件）| 11,746 | 3.075 | 2.754 | 2.353 |
| 自然灾害（pure）| 359 | 3.485（**+0.41**）| 3.230（**+0.48**）| 2.447（+0.09）|
| 人为事故（pure）| 67 | 3.433（+0.36）| 3.000（+0.25）| 2.224（-0.13）|
| 重大疾病（pure）| 384 | 3.608（**+0.53**）| 2.908（+0.15）| 2.100（-0.25）|
| 经济恶化（pure）| 26 | 4.000（**+0.93**）| 3.077（+0.32）| 2.154（-0.20）|

> "pure"= 仅遭受该单一冲击且无意外之财，与 B1/B2 baseline 的样本定义完全一致。

**关键规律（LLM 需要复现）：**
1. **h5103 冲击效应排序**：经济恶化 > 重大疾病 > 自然灾害 ≈ 人为事故
2. **h5104 冲击效应排序**：自然灾害 > 经济恶化 > 人为事故 > 重大疾病（收入降幅）
3. **h5105 的反向规律**：重大疾病/经济恶化组的消费反而低于控制组（可能因为医疗支出挤占其他消费，或收入约束导致消费收缩）—— 这是反直觉的，适合检验 LLM 能否捕捉

---

## 2. 抽样设计

### 2.1 样本规模

| 组别 | pure 样本量 | 有效（Y 无缺失）| 本次抽取 |
|------|:----------:|:--------------:|:-------:|
| 自然灾害 | 359 | 353 | **60 户** |
| 人为事故 | 67 | 66 | **全部 66 户** |
| 重大疾病 | 384 | 376 | **60 户** |
| 经济恶化 | 26 | 26 | **全部 26 户** |
| 控制组 | 11,746 | ~11,600 | **100 户** |
| **合计** | | | **≈ 312 户** |

> 经济恶化和人为事故样本量小，取全部；其余随机抽样（`random_state=42`）。
> 与 B1/B2 baseline 的 70/30 holdout 数据不重叠（B1/B2 用的是训练+测试完整样本，LLM 用独立随机子集）。

### 2.2 纯冲击定义（与 baseline 一致）

```python
pure_disaster = (treat_disaster == 1) & (n_negative_shocks == 1) & (treat_windfall == 0)
pure_manmade  = (treat_manmade  == 1) & (n_negative_shocks == 1) & (treat_windfall == 0)
pure_illness  = (treat_illness  == 1) & (n_negative_shocks == 1) & (treat_windfall == 0)
pure_econ     = (treat_econ     == 1) & (n_negative_shocks == 1) & (treat_windfall == 0)
strict_control = (n_negative_shocks == 0) & (treat_windfall == 0)
```

---

## 3. Prompt 设计

### 3.1 Traits（人口统计部分，沿用 2B 框架）

使用 2017 期变量作为背景（与 baseline 控制变量对齐）：

```python
traits = {
    # 人口统计（2017 期，外生）
    "gender":            ...,   # sex_17
    "age":               ...,   # age_17
    "education":         ...,   # edu_17
    "residence_type":    ...,   # rural_17（城乡）
    "province":          ...,   # prov
    "region":            ...,   # region
    # 客观经济条件（2017 期，冲击前基期）
    "annual_income_2017_CNY":   ...,   # total_income_17
    "income_national_pct_2017": ...,   # 收入百分位（基于全样本）
    "total_assets_2017_CNY":    ...,   # total_asset_17
    "total_debt_2017_CNY":      ...,   # total_debt_17
    "risk_preference":          ...,   # h3104（2019 期，视为稳定特质）
    # ← 2D 新增：冲击信息
    "shock_type":        "natural disaster" / "man-made accident" /
                         "serious illness" / "economic deterioration" /
                         "no major unexpected event",
    "shock_year":        int / None,   # h3117_exinteger{i}
}
```

> **为什么用 2017 期经济变量而不是 2019 期？**
> 2D 的逻辑是"冲击发生后，结果如何"，因此基期背景应使用冲击前（2017 年）的状态，
> 与 B1/B2 baseline 的控制变量保持一致，确保可比性。

### 3.2 System Prompt 差异化设计

**处理组（有冲击）：**
```
You are the head of a Chinese household. Between 2017 and 2018,
your household experienced a [shock_type] in [shock_year].
Based on your household's background before this event,
answer the following survey questions about your household's
financial situation in 2018. Reply with the option number only.
```

**控制组（无冲击）：**
```
You are the head of a Chinese household. Between 2017 and 2018,
your household did not experience any major unexpected events
(no disasters, accidents, illness, or economic deterioration).
Based on your household's background, answer the following
survey questions about your household's financial situation in 2018.
Reply with the option number only.
```

### 3.3 题目（与 2B 完全相同，CHFS 原文）

| 题号 | 题目 | 选项 |
|------|------|------|
| h5103 | 总的来看，去年您家总体收支状况如何？| 1-5（收入远大→远小于支出）|
| h5104 | 与 2016 年相比，去年您家总收入状况如何？| 1-5（增加很多→减少很多）|
| h5105 | 与 2016 年相比，去年您家总的消费支出状况如何？| 1-5（增加很多→减少很多）|

三题独立 Survey（避免前题答案污染后题，与 2B 设计一致）。

---

## 4. 评估框架

2D 的评估分三层，从粗到细：

### 4.1 层次一：冲击方向检验（Direction Test）

**问题**：LLM 能否正确判断每类冲击的方向？

对每个冲击类型 × 目标变量组合，计算：
- `LLM_treated_mean`：LLM 预测的冲击组均值
- `LLM_control_mean`：LLM 预测的控制组均值
- `LLM_delta`：LLM 预测的处理效应 = treated_mean − control_mean
- `True_delta`：真实处理效应（见 Section 1 表格）

**判断标准**：
- ✅ 方向正确：`sign(LLM_delta) == sign(True_delta)`
- ⚠ 量级偏差：`|LLM_delta - True_delta|`
- ❌ 方向错误：尤其检验 h5105（真实值中多数冲击组消费低于控制组，反直觉）

### 4.2 层次二：分组 JSD + Accuracy

对每个（冲击类型 × 目标变量）组合，在该组内计算：
- LLM 预测分布 vs 真实分布的 JSD
- 个体 Accuracy、MAE

与 B1/B2 baseline 的同组 JSD 对比：

| 冲击类型 | 目标 | B1 JSD | B2 JSD | B3a JSD | B3a vs B2 |
|---------|------|:------:|:------:|:-------:|:---------:|
| 自然灾害 | h5103 | 0.176 | 0.162 | TBD | TBD |
| 自然灾害 | h5104 | 0.080 | 0.077 | TBD | TBD |
| ... | ... | ... | ... | ... | ... |

### 4.3 层次三：冲击效应量级对比（Treatment Effect Comparison）

将 LLM 的 delta 与 B1/B2 的估计进行对比：

```
真实 Delta     = E[Y | shocked] − E[Y | control]          (来自真实数据)
B1 coef        = OLS/Ordered Logit 的 shock 系数           (来自 2D baseline)
B2 importance  = XGBoost feature importance for shock var  (参考)
LLM Delta      = E[LLM_pred | shocked] − E[LLM_pred | control]
```

**核心比较表（以 h5103 为例）：**

| 冲击 | 真实 Δ | B1 coef | LLM Δ | 方向✓? |
|------|:------:|:-------:|:-----:|:-----:|
| 自然灾害 | +0.41 | TBD | TBD | TBD |
| 人为事故 | +0.36 | TBD | TBD | TBD |
| 重大疾病 | +0.53 | TBD | TBD | TBD |
| 经济恶化 | +0.93 | TBD | TBD | TBD |

### 4.4 附加：冲击严重程度排序检验

将 4 类冲击按 LLM_delta 排序，看是否与真实排序一致：

- 真实 h5103 排序：经济恶化 > 重大疾病 > 自然灾害 ≈ 人为事故
- 真实 h5104 排序：自然灾害 > 经济恶化 > 人为事故 > 重大疾病
- 真实 h5105 排序（delta 为负）：重大疾病 > 经济恶化 > 人为事故 > 自然灾害

用 Spearman 秩相关衡量 LLM 排序 vs 真实排序的一致性（4 个点）。

---

## 5. 与 B1/B2 的可比性说明

| 维度 | B1/B2 baseline | B3a LLM |
|------|---------------|---------|
| 样本来源 | 追踪样本（12,638 户）70/30 split | 追踪样本随机子集（~312 户）|
| 评估集 | ~2,800–2,900 户（30% holdout）| ~312 户 |
| 输入信息 | 2017 期控制变量 + 冲击哑变量 | 2017 期 demographics + 冲击自然语言描述 |
| 输出 | 1-5 预测值 | 1-5 预测值 |
| 可比指标 | JSD、Accuracy（各冲击组内）| JSD、Accuracy（各冲击组内）|

> **注意**：B3a 的 N 远小于 B1/B2（~312 vs ~2,900），JSD 的采样误差更大。
> 评估时应在各冲击组内单独计算，并报告 95% bootstrap CI（组内 n 约 26-100）。

---

## 5b. Task 2：冲击下的消费结构规划

### 5b.1 为什么要测消费结构？

真实数据（Fig 2D-4）显示，不同冲击对消费结构的影响**极为悬殊**：

| 冲击类型 | 医疗占比 | 食品占比 | 核心规律 |
|---------|:-------:|:-------:|---------|
| 控制组（无事件）| 11.7% | 34.1% | 基准 |
| 自然灾害 | 14.4%（+2.7ppt）| 33.5%（-0.6ppt）| **结构几乎不变** |
| 人为事故 | 29.3%（+17.6ppt）| 19.3%（-14.8ppt）| 医疗暴涨，食品被大幅挤出 |
| 重大疾病 | **41.7%（+30.0ppt）**| 22.1%（-12.0ppt）| 医疗占比翻3.6倍，极端挤出效应 |
| 经济恶化 | 28.7%（+17.0ppt）| 26.6%（-7.5ppt）| 医疗显著上升 |

这是检验 LLM **机制理解深度**的绝佳测试：

- **区分度高**：自然灾害 vs 重大疾病的消费结构几乎是两个极端，LLM 能区分吗？
- **反直觉**：经济恶化时医疗占比也大幅上升（可能因为平时因贫困推迟的就医需求），LLM 能捕捉吗？
- **挤出效应**：医疗支出上升 → 食品占比下降，LLM 的预算约束直觉是否成立？

### 5b.2 Prompt 设计

在感知预测（Task 1）的 traits 基础上，**新增总消费金额字段**：

```python
traits["annual_consumption_2018_CNY"] = int(row["total_consump_19"])
```

5 道数值题（`QuestionNumerical`，0–100），询问各类消费占总消费的百分比：

| 问题 | 类别 |
|------|------|
| q_food_pct | 食品饮食（food and beverages）|
| q_resident_pct | 居住（housing: rent/mortgage/utilities）|
| q_travel_pct | 交通通信（transportation and communication）|
| q_educ_pct | 教育文娱（education and entertainment）|
| q_medical_pct | 医疗保健（healthcare and medical）|

5 题放入同一个 Survey，事后归一化（5 类之和 → 100%，other = 100 − sum）。

### 5b.3 核心评估

**（1）医疗占比偏移检验（最核心）**

各组医疗占比均值：LLM 预测 vs 真实

| 冲击类型 | 真实医疗占比 | LLM预测医疗占比 | Δ真实 | ΔLLM | 方向✓? |
|---------|:----------:|:--------------:|:----:|:----:|:-----:|
| 控制组 | 11.7% | TBD | — | — | — |
| 自然灾害 | 14.4% | TBD | +2.7ppt | TBD | TBD |
| 人为事故 | 29.3% | TBD | +17.6ppt | TBD | TBD |
| 重大疾病 | 41.7% | TBD | +30.0ppt | TBD | TBD |
| 经济恶化 | 28.7% | TBD | +17.0ppt | TBD | TBD |

**（2）食品占比挤出检验**

预期：医疗上升 → 食品下降（预算约束）。计算跨组的 Pearson 相关（5 个组的医疗均值 vs 食品均值负相关）。

**（3）冲击排序检验（医疗占比）**

真实排序：重大疾病（41.7%）> 经济恶化（28.7%）≈ 人为事故（29.3%）> 自然灾害（14.4%）> 控制组（11.7%）

LLM 预测排序的 Spearman ρ（5 个组的医疗均值 vs 真实排序）。

**（4）消费结构 JSD（各冲击组内）**

每个冲击组内，比较 LLM 规划的消费结构 vs 真实消费结构（6类占比向量的 JSD）。

### 5b.4 为什么不与 B1/B2 对比？

B1/B2 baseline（`step2d_baseline_predictive.py`）只预测了 h5103/h5104/h5105 这三个有序变量，**没有对消费结构做预测**。因此 Task 2 消费结构部分只能与 B0（真实数据）直接对比，无法引入 B1/B2 这一层。

---

## 6. edsl 执行规划

### 6.1 运行结构

```python
# 312 个 agents，按组标记 shock_type
agents_all = AgentList([...])   # 60 disaster + 66 manmade + 60 illness + 26 econ + 100 ctrl

# 三题各独立一个 Survey
survey_h5103 = Survey([q_h5103])
survey_h5104 = Survey([q_h5104])
survey_h5105 = Survey([q_h5105])

# 各跑一次
results_103 = survey_h5103.by(agents_all).by(model).run()
results_104 = survey_h5104.by(agents_all).by(model).run()
results_105 = survey_h5105.by(agents_all).by(model).run()
```

### 6.2 成本估算

| 任务 | Agent 数 | 题目数 | API 调用 | 预估费用 |
|------|:--------:|:------:|:--------:|:-------:|
| Task 1：感知预测（3题独立）| ~312 | 3 | ~936 | < $0.08 |
| Task 2：消费结构（5题同一Survey）| ~312 | 5 | ~1,560 | < $0.12 |
| **合计** | | | **~2,496** | **< $0.20** |

预估运行时间：15–30 分钟（5 轮 API 调用）。

---

## 7. 输出文件清单

| 文件 | 内容 |
|------|------|
| `b3a_2d_sample.csv` | ~312 户抽样数据（含冲击标签）|
| `table_b3a_2d_sampling.csv` | 各冲击组与全样本分布对比 |
| `b3a_2d_sample.csv` | ~312 户抽样数据（含冲击标签）|
| `table_b3a_2d_sampling.csv` | 各冲击组与全样本分布对比 |
| `b3a_2d_t1_raw_h5103.csv` | Task1 edsl 原始结果（h5103）|
| `b3a_2d_t1_raw_h5104.csv` | Task1 edsl 原始结果（h5104）|
| `b3a_2d_t1_raw_h5105.csv` | Task1 edsl 原始结果（h5105）|
| `b3a_2d_t2_raw.csv` | Task2 edsl 原始结果（5类消费）|
| `b3a_2d_predictions.csv` | 每户：冲击类型 + 真实值 + LLM 预测（Task1）|
| `b3a_2d_consumption.csv` | 每户：真实消费占比 + LLM 规划占比（Task2）|
| `table_b3a_2d_direction.csv` | **方向检验**：4冲击 × 3目标的 Δ 对比（真实 vs LLM）|
| `table_b3a_2d_jsd.csv` | 各组 JSD + Acc（LLM vs B1 vs B2，Task1）|
| `table_b3a_2d_medical_shift.csv` | **医疗占比偏移**：5组（含控制）真实 vs LLM（Task2）|
| `table_b3a_2d_full_compare.csv` | 全层级汇总对比表 |
| `fig_b3a_2d_direction.png` | 处理效应对比图（真实 vs LLM，4冲击 × 3目标）|
| `fig_b3a_2d_jsd.png` | JSD 分组对比图（B1/B2/B3a）|
| `fig_b3a_2d_ranking.png` | 冲击严重程度排序（h5103 + 医疗占比）：LLM vs 真实 |
| `fig_b3a_2d_consumption.png` | 消费结构堆积图（5冲击组：真实 vs LLM）|

---

## 8. 代码文件规划

```
code/2D/LLM/
├── B3a_2D_LLM_baseline_plan.md   ← 本文档
├── b3a_2d_01_sample.py           — 抽样（5组）+ 分布验证
├── b3a_2d_02_task1_perception.py — Task1：感知预测（3题独立Survey）
├── b3a_2d_03_task2_consumption.py — Task2：消费结构规划（5题同Survey）
└── b3a_2d_04_evaluate.py         — 评估 + 对比 + 全部可视化

outputs/2D/LLM/
└── （各输出文件）
```

---

## 9. 关键设计决策

| 决策 | 选择 | 理由 |
|------|------|------|
| 为何用 2017 期经济变量而非 2019 | 2017 期是冲击前基期 | 与 baseline 控制变量对齐；2019 期经济状况已受冲击影响，不应作为"背景" |
| 控制组 prompt 是否明确说"无事件" | **是** | 必须区分"有冲击"vs"无冲击"，否则 LLM 无法做对比判断 |
| 三题是否共用同一 Survey | **否（独立运行）** | 避免前题答案（如 h5103）影响后题（h5105），与 2B 一致 |
| 经济恶化/人为事故取全部 | **是** | 样本量过小（26/66），不能再抽样 |
| h5105 的"反向效应"是否需要特别说明 | **不在 prompt 中提示** | B3a 测原始 LLM 能力，不能给任何提示；反向效应本身是检验点 |
| 是否测异质性 | **不作为主要任务** | 各冲击组 n 太小（26–66），异质性分析统计功效不足；留给 B3b |

---

## 10. 预期结果与研究意义

**预期 LLM 表现较好的地方：**
- h5103 方向：LLM 应普遍预测冲击组"收支更差"（方向正确率预计 > 3/4）
- 经济恶化效应最强：LLM 有较强的经济直觉

**预期 LLM 表现较差的地方：**

*Task 1（感知预测）：*
- **h5105 反向效应**：真实数据中冲击组消费低于控制组（重大疾病 -0.25，经济恶化 -0.20），LLM 可能直觉上预测"消费增加"（因为医疗支出），方向与真实相反
- **冲击效应量级**：LLM 可能夸大或低估效应强度
- **排序准确性**：尤其是 h5104 排序（自然灾害收入影响最大，这与 LLM 的"重大疾病=最严重"直觉可能冲突）

*Task 2（消费结构）：*
- **重大疾病医疗占比**：真实值高达 41.7%，LLM 是否能预测到这一极端比例？
- **自然灾害结构不变**：LLM 可能对"灾害→消费结构不变"这一反直觉结果估计失误（直觉上会认为灾害影响结构）
- **挤出效应量级**：LLM 是否理解医疗支出上升会显著压缩食品和交通消费？
- **"其他"归零问题**（与 2B Task2 一样）：5 道题设计导致 LLM 不留 residual

这些偏差将直接指导 B3b 校准的设计方向。

---

*方案版本：v1.1 | 日期：2026-03-20 | 相比 v1.0：新增 Task 2 冲击下消费结构规划，参照 Fig 2D-4*
