# 2D Baseline Outputs

This folder stores the statistical predictive benchmark used for comparison in the Section 4 mechanism-validation module.

## Design

- Data: `Data-panel/master_panel_tracking.csv`
- Treated sample: single-shock-only households for one focal negative shock
- Treated shock-year rule: `shock_year==2018`
- Control sample: strict no-event households
- Targets: `h5103`, `h5104`, `h5105`
- Models: Ordered Logit and XGBoost
- Split: 70/30 holdout with `random_state=42`

## Files

- `table_2d_baseline_ordered_logit_metrics.csv`
- `table_2d_baseline_xgboost_metrics.csv`
- `table_2d_baseline_comparison.csv`
- `table_2d_baseline_run_manifest.csv`
- `fig_2d_baseline_model_comparison.png`
