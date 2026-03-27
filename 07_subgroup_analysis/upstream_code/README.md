# Upstream Code Map

This folder keeps the upstream scripts that correspond to the benchmark inputs
used by `code/subgroup_analysis.py`.

## 2B Inputs

- `inputs/2B/LLM_500/b3a_sample_500.csv`
  from `upstream_code/2B/LLM_500/b3a_01_sample500_check.py`
- `inputs/2B/LLM_500/b3a_t1_predictions.csv`
  from `upstream_code/2B/LLM_500/b3a_02_task1_perception.py`
- `inputs/2B/LLM_500/b3a_t2_consumption.csv`
  from `upstream_code/2B/LLM_500/b3a_03_task2_consumption.py`
- `inputs/2B/LLM/b3a_sample_200.csv`
  from `upstream_code/2B/LLM/b3a_01_sample_and_check.py`
- `inputs/2B/model_compare/*/t1_predictions.csv`
  from `upstream_code/2B/model_compare/pipeline.py`
  batch entry: `upstream_code/2B/model_compare/run_all.py`
- `inputs/2B/table_2b4_baseline_comparison.csv`
  from `upstream_code/2B/step2b_static_fitting.py`

## 2D Inputs

- `inputs/2D/LLM/rerun_2026-03-25/b3a_2d_sample.csv`
  from `upstream_code/2D/LLM/b3a_2d_01_sample.py`
- `inputs/2D/LLM/rerun_2026-03-25/b3a_2d_predictions.csv`
  from `upstream_code/2D/LLM/b3a_2d_02_task1_perception.py`
- `inputs/2D/LLM/rerun_2026-03-25/b3a_2d_t2_consumption.csv`
  from `upstream_code/2D/LLM/b3a_2d_03_task2_consumption.py`
- `inputs/2D/LLM/model_comparison/*/b3a_2d_predictions.csv`
  from `upstream_code/2D/LLM/run_model_comparison.py`
  comparison summary: `upstream_code/2D/LLM/compare_models.py`
- `inputs/2D/table_2d3_heterogeneity.csv`
  from `upstream_code/2D/step2d_mechanism.py`
- `inputs/2D/table_2d_baseline_comparison.csv`
  from `upstream_code/2D/baseline/step2d_baseline_predictive.py`
