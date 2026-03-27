# Subgroup Analysis

This folder is a compact, self-contained package for the subgroup-analysis stage.

## Structure

- `code/subgroup_analysis.py`: subgroup-analysis script
- `upstream_code/`: upstream scripts that generate the benchmark inputs used here
- `inputs/`: minimal upstream files actually read by the script
- `outputs/`: subgroup-analysis tables and figures generated from those inputs

## Why The Earlier Copy Was Large

The earlier copy mirrored full upstream benchmark directories and pulled in
large intermediate files such as:

- `t2_raw.csv`
- `b3a_2d_t2_raw.csv`
- `t1_raw_h5103.csv`, `t1_raw_h5104.csv`, `t1_raw_h5105.csv`
- per-model raw dumps, logs, and figures not needed by subgroup analysis

Those raw/intermediate files dominated the size. This folder keeps only the
minimal inputs plus the generated subgroup-analysis outputs.

## Run

From this folder:

```bash
python3 code/subgroup_analysis.py
```
