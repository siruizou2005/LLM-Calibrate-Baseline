# LLM Household Economic Behavior Calibration

This repository is a cleaned, report-oriented project package for benchmarking how well large language models can approximate heterogeneous household economic behavior using the China Household Finance Survey (CHFS).

The current package corresponds to the preliminary benchmark stage. It combines panel construction, descriptive evidence, econometric and machine-learning baselines, uncalibrated LLM experiments, and the report source used to assemble the current write-up.

## Project Scope

The core research question is whether nationally representative household survey data can be used as a calibration target for LLM-based "digital households." The benchmark is organized around three layers:

1. Static fit: do simulated distributions match the observed 2019 cross-section?
2. Cross-wave prediction: can earlier-wave household traits help predict later outcomes?
3. Mechanism validation: do simulated households react to shocks in behaviorally plausible directions?

The baseline hierarchy used throughout the project is:

- `B0`: observed CHFS outcomes and distributions
- `B1`: ordered-logit benchmark
- `B2`: XGBoost benchmark
- `B3a`: uncalibrated LLM elicitation benchmark

## Repository Layout

- `00_overview/`: minimal public-facing orientation notes
- `01_data_foundation/`: panel-building script and compact codebook materials
- `02_section2_data_and_sample/`: descriptive statistics code and report-ready outputs
- `03_section3_static_fit/`: static-fit benchmarks, including B1/B2 baselines and B3a LLM outputs
- `04_section4_mechanism_validation/`: empirical shock-response checks, predictive baselines, and 2D LLM mechanism exercises
- `05_section5_b3a_unified_comparison/`: scripts and consolidated outputs for the unified comparison stage
- `06_report_source/`: LaTeX source, report-asset builder, curated source outputs, and the current PDF report
- `07_subgroup_analysis/`: compact subgroup-analysis package with minimal inputs, runnable code, generated outputs, and the related upstream scripts

## What Is Included

- Analysis scripts used to build the report tables and figures
- Curated intermediate outputs that are useful for inspection and verification
- Compact comparison tables and selected LLM output summaries used in the report
- Report-source files and the latest compiled progress report

## What Is Intentionally Excluded

- Raw CHFS data files such as `.dta` and `.sqlite`
- Cache and system artifacts such as `__pycache__/`, `.pyc`, and `.DS_Store`
- Historical archives and checkpoint directories
- LaTeX intermediate files such as `.aux`, `.log`, and `.out`
- Large raw CSV dumps of LLM responses; only the cleaned outputs most relevant for the report and result checking are retained

## Reading This Repository

This package should be read as a clean research repository rather than a turnkey replication bundle. The raw CHFS source data are not distributed here, and a subset of analysis scripts still assumes the original local workspace layout for data access.

For a fast orientation, start with:

1. `06_report_source/outputs/CHFS_Calibration_Progress_Report_v1_20260320.pdf`
2. The public summaries in `00_overview/` and the root `README.md`
3. Section-specific code and outputs in `03_section3_static_fit/`, `04_section4_mechanism_validation/`, and `05_section5_b3a_unified_comparison/`
