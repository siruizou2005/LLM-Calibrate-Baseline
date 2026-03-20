"""
build_panel.py
==============
Build the CHFS 2015/2017/2019 master panel dataset.

Output:
  master_panel.csv              - full panel (all 2019_hh rows)
  master_panel_tracking.csv     - 3-wave balanced panel (panel_15_17_19==1)
  master_panel.db               - SQLite database with both tables
  build_log.txt                 - run log

Cross-wave linking:
  All files share a persistent household tracking ID in the 'hhid' column.
  New households in each wave get an hhid like 2019XXXXXX; tracked households
  retain their original ID from the first wave they appeared in.
  Therefore merging on 'hhid' correctly links the same household across waves.

  2017_master is individual-level (household vars repeated per member);
  we deduplicate by hhid (first row) to get one row per household.
"""

import sqlite3
import sys
import os
import logging
from datetime import datetime

import pandas as pd
import numpy as np

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB = {
    "hh19":      os.path.join(BASE, "Data-db/2019/chfs2019_hh_pub_v1_20260131.sqlite"),
    "master19":  os.path.join(BASE, "Data-db/2019/chfs2019_master_hh_pub_v1_20260131.sqlite"),
    "ind19":     os.path.join(BASE, "Data-db/2019/chfs2019_ind_pub_v1_20260131.sqlite"),
    "hh17":      os.path.join(BASE, "Data-db/2017/chfs2017_hh_202206.sqlite"),
    "master17":  os.path.join(BASE, "Data-db/2017/chfs2017_master_202206.sqlite"),
    "ind17":     os.path.join(BASE, "Data-db/2017/chfs2017_ind_202206.sqlite"),
    "hh15":      os.path.join(BASE, "Data-db/2015/chfs2015_hh_20191120_version14.sqlite"),
    "ind15":     os.path.join(BASE, "Data-db/2015/chfs2015_ind_20191120_version14.sqlite"),
}

# ── Logging ─────────────────────────────────────────────────────────────────────
log_path = os.path.join(BASE, "build_log.txt")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(message)s",
    handlers=[
        logging.FileHandler(log_path, mode="w", encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger(__name__)
log.info(f"Starting build_panel.py  [{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}]")


# ── Core helper ─────────────────────────────────────────────────────────────────
def read_sqlite(db_path: str, cols: list[str], hhead_filter: bool = False) -> pd.DataFrame:
    """
    Read specified columns from a chunked CHFS SQLite file.

    The file stores data across multiple tables (data_part_001, data_part_002, …)
    due to SQLite's 2 000-column limit.  A metadata table __meta_columns maps
    each column to its part.  We read only the required parts and JOIN on __rowid.

    Parameters
    ----------
    db_path : str
        Path to the .sqlite file.
    cols : list[str]
        Column names to extract (excluding __rowid, which is always added).
    hhead_filter : bool
        If True, keep only rows where hhead == 1 (for individual-level files).

    Returns
    -------
    pd.DataFrame  (one row per observation; __rowid dropped)
    """
    try:
        conn = sqlite3.connect(db_path)

        # 1. Load column→part mapping
        meta = pd.read_sql(
            "SELECT column_name, part_name FROM __meta_columns", conn
        )
        available = set(meta["column_name"])

        # 2. Include hhead if filtering
        needed = set(cols)
        if hhead_filter:
            if "hhead" in available:
                needed.add("hhead")
            else:
                log.warning(f"  hhead not found in {os.path.basename(db_path)}; filter skipped")
                hhead_filter = False

        # 3. Warn about missing columns; only use available ones
        missing = needed - available - {"hhead"}
        for m in sorted(missing):
            log.warning(f"  Column '{m}' not in {os.path.basename(db_path)}; skipped")
        needed = needed & available

        # 4. Map column → part
        part_map: dict[str, list[str]] = {}
        for _, row in meta[meta["column_name"].isin(needed)].iterrows():
            part_map.setdefault(row["part_name"], []).append(row["column_name"])

        if not part_map:
            log.warning(f"  No valid columns found in {os.path.basename(db_path)}")
            conn.close()
            return pd.DataFrame()

        # 5. Read each part (only required columns + __rowid)
        dfs = []
        for part, part_cols in part_map.items():
            select_cols = ", ".join(['"__rowid"'] + [f'"{c}"' for c in part_cols])
            df_part = pd.read_sql(f"SELECT {select_cols} FROM {part}", conn)
            dfs.append(df_part)

        # 6. JOIN all parts on __rowid
        result = dfs[0]
        for df_part in dfs[1:]:
            result = result.merge(df_part, on="__rowid", how="inner")

        conn.close()

        # 7. Apply hhead filter
        if hhead_filter and "hhead" in result.columns:
            result = result[result["hhead"] == 1].copy()

        result = result.drop(columns=["__rowid"], errors="ignore")
        if hhead_filter:
            result = result.drop(columns=["hhead"], errors="ignore")

        log.info(f"  Read {len(result):>7,} rows × {len(result.columns)} cols "
                 f"from {os.path.basename(db_path)}")
        return result

    except Exception as e:
        log.error(f"  FAILED reading {os.path.basename(db_path)}: {e}")
        return pd.DataFrame()


# ── Step 0: Schema probe ────────────────────────────────────────────────────────
log.info("=" * 70)
log.info("STEP 0 — Schema probe")
for label, path in DB.items():
    try:
        conn = sqlite3.connect(path)
        n = pd.read_sql("SELECT COUNT(*) as n FROM data_part_001", conn).iloc[0, 0]
        ncols = pd.read_sql(
            "SELECT COUNT(*) as n FROM __meta_columns", conn
        ).iloc[0, 0]
        conn.close()
        log.info(f"  {label:<12} {n:>7,} rows  {ncols:>5} cols  {os.path.basename(path)}")
    except Exception as e:
        log.error(f"  {label}: {e}")


# ── Step 1: Extract each source ─────────────────────────────────────────────────
log.info("=" * 70)
log.info("STEP 1 — Extract columns from each source")

# ① 2019_hh → outcomes, shocks, risk preference, financial literacy
log.info("① 2019_hh")
hh19_cols = [
    "hhid", "istracking",
    # Financial attention & risk preference
    "h3101",   # attention to financial/economic news
    "h3104",   # investment risk-return preference (risk tolerance)
    # Financial literacy
    "h3105",   # interest rate calculation
    "h3106",   # real return under inflation
    "h3107",   # lottery choice (risk attitude)
    "h3108",   # loss-gain lottery: small amount
    "h3109",   # loss-gain lottery: large amount
    "h3112",   # mainboard vs ChiNext risk
    "h3113",   # equity vs bond fund risk
    "h3114",   # govt vs corp bond risk
    "h3115",   # diversification principle
    # Shock events (2019 specific)
    "h3117",           # major life event (multi-response parent item)
    "h3117_1_mc",      # natural disaster
    "h3117_2_mc",      # man-made disaster
    "h3117_3_mc",      # major illness
    "h3117_4_mc",      # severe household economic deterioration
    "h3117_5_mc",      # windfall gain
    "h3117_7788_mc",   # none of the above
    "h3117_exinteger1",  # natural disaster year
    "h3117_exinteger2",  # man-made disaster year
    "h3117_exinteger3",  # major illness year
    "h3117_exinteger4",  # severe economic deterioration year
    "h3117_exinteger5",  # windfall gain year
    # Tax reform (2019 specific)
    "h5101",   # income increased after personal income tax reform
    "h5102",   # consumption increased after personal income tax reform
    "h5103",   # overall income-expenditure balance
    "h5104",   # income compared to 2016
    "h5105",   # consumption compared to 2016
]
df_hh19 = read_sqlite(DB["hh19"], hh19_cols)

# ② 2019_master_hh → income, assets, consumption, geography
log.info("② 2019_master_hh")
master19_cols = [
    "hhid",
    # Geography
    "rural", "istowns", "prov", "prov_code", "city_lab", "county_lab",
    "region", "city_level",
    # Weight
    "wgt_hh",
    # Income
    "total_income", "total_income_adj",
    "hhwage_inc", "hhwage_inc_adj",
    "agri_inc", "agri_inc_adj",
    "busi_inc", "busi_inc_adj",
    "prop_inc", "prop_inc_adj",
    "transfer_inc", "transfer_inc_adj",
    # Consumption
    "total_consump", "food_con", "medical_con", "resident_con",
    "travel_con", "educ_con",
    # Assets & debt
    "total_asset", "hous_asset", "finc_asset", "total_debt", "hous_debt",
    # Compensation
    "hous_comp", "land_comp", "hhmed_reimb",
]
df_master19 = read_sqlite(DB["master19"], master19_cols)
# Rename per plan (hous→house, finc→fina)
df_master19 = df_master19.rename(columns={
    "hous_asset": "house_asset_19",
    "finc_asset": "fina_asset_19",
    "hous_comp": "house_comp_19",
    "hous_debt": "house_debt_19",
    "total_income": "total_income_19",
    "total_income_adj": "total_income_adj_19",
    "hhwage_inc": "hhwage_inc_19",
    "agri_inc": "agri_inc_19",
    "busi_inc": "busi_inc_19",
    "prop_inc": "prop_inc_19",
    "transfer_inc": "transfer_inc_19",
    "total_consump": "total_consump_19",
    "total_asset": "total_asset_19",
    "total_debt": "total_debt_19",
})

# ③ 2019_ind (hhead==1) → household head demographics
log.info("③ 2019_ind (hhead==1)")
ind19_cols = ["hhid", "a2003", "a2005", "a2012"]
df_ind19 = read_sqlite(DB["ind19"], ind19_cols, hhead_filter=True)
df_ind19 = df_ind19.rename(columns={
    "a2003": "sex_19",
    "a2005": "birthyr_19",
    "a2012": "edu_19",
})
df_ind19["age_19"] = 2019 - pd.to_numeric(df_ind19["birthyr_19"], errors="coerce")

# ④ 2017_hh → risk preference, financial literacy from 2017 wave
log.info("④ 2017_hh")
hh17_cols = [
    "hhid",
    "h3101",   # financial attention
    "h3104",   # risk-return preference
    "h3105",   # interest rate literacy
    "h3106",   # inflation literacy
    "h3107",   # lottery choice
    "h3108",   # loss-gain lottery small
    "h3109",   # loss-gain lottery large
    "h3110",   # familiarity with stocks/bonds/funds
    "h3111",   # stock vs fund risk
    "h3112",   # mainboard vs ChiNext
    "h3113",   # equity vs bond fund
    "h3114",   # govt vs corp bond
    "h3115",   # diversification
]
df_hh17 = read_sqlite(DB["hh17"], hh17_cols)
# Add _17 suffix to all non-hhid cols
df_hh17 = df_hh17.rename(columns={
    c: f"{c}_17" for c in df_hh17.columns if c != "hhid"
})

# ⑤ 2017_master (individual-level, dedup by hhid) → 2017 income/assets
log.info("⑤ 2017_master (dedup by hhid)")
master17_cols = [
    "hhid",
    # Geography
    "rural", "prov", "prov_code", "weight_hh",
    # Income
    "total_income", "hhwage_inc", "agri_inc", "busi_inc", "prop_inc", "transfer_inc",
    # Consumption
    "total_consump", "food_con", "medical_con",
    # Assets & debt
    "total_asset", "total_debt",
    "fina_asset", "house_asset", "agri_asset", "busi_asset",
    "fina_debt", "house_debt",
]
df_master17 = read_sqlite(DB["master17"], master17_cols)
# Deduplicate: household vars are repeated for each member → keep first
df_master17 = df_master17.drop_duplicates(subset=["hhid"], keep="first")
log.info(f"  After dedup: {len(df_master17):,} rows")
# Add _17 suffix
df_master17 = df_master17.rename(columns={
    c: f"{c}_17" for c in df_master17.columns if c != "hhid"
})

# ⑥ 2017_ind (hhead==1) → 2017 household head demographics
log.info("⑥ 2017_ind (hhead==1)")
ind17_cols = ["hhid", "a2003", "a2005", "a2012"]
df_ind17 = read_sqlite(DB["ind17"], ind17_cols, hhead_filter=True)
df_ind17 = df_ind17.rename(columns={
    "a2003": "sex_17",
    "a2005": "birthyr_17",
    "a2012": "edu_17",
})
df_ind17["age_17"] = 2017 - pd.to_numeric(df_ind17["birthyr_17"], errors="coerce")

# ⑦ 2015_hh → risk preference, assets, income
log.info("⑦ 2015_hh")
hh15_cols = [
    "hhid",
    "a4003",          # risk-return preference (gamble/investment choice)
    "asset",          # total assets
    "debt",           # total debt
    "total_income",   # household income 2014
    "total_consump",  # total consumption
]
df_hh15 = read_sqlite(DB["hh15"], hh15_cols)
df_hh15 = df_hh15.rename(columns={
    "a4003": "risk_15",
    "asset": "total_asset_15",
    "debt": "total_debt_15",
    "total_income": "total_income_15",
    "total_consump": "total_consump_15",
})

# ⑧ 2015_ind (hhead==1) → 2015 household head demographics
log.info("⑧ 2015_ind (hhead==1)")
ind15_cols = ["hhid", "a2003", "a2005", "a2012"]
df_ind15 = read_sqlite(DB["ind15"], ind15_cols, hhead_filter=True)
df_ind15 = df_ind15.rename(columns={
    "a2003": "sex_15",
    "a2005": "birthyr_15",
    "a2012": "edu_15",
})
df_ind15["age_15"] = 2015 - pd.to_numeric(df_ind15["birthyr_15"], errors="coerce")


# ── Step 2: Merge ────────────────────────────────────────────────────────────────
log.info("=" * 70)
log.info("STEP 2 — LEFT JOIN all sources onto 2019_hh base")

panel = df_hh19.copy()
log.info(f"  Base (2019_hh):    {len(panel):>7,} rows")

for df, label in [
    (df_master19, "2019_master_hh"),
    (df_ind19,    "2019_ind"),
    (df_hh17,     "2017_hh"),
    (df_master17, "2017_master"),
    (df_ind17,    "2017_ind"),
    (df_hh15,     "2015_hh"),
    (df_ind15,    "2015_ind"),
]:
    if df.empty:
        log.warning(f"  {label}: empty — skipping merge")
        continue
    before = len(panel)
    panel = panel.merge(df, on="hhid", how="left")
    log.info(f"  After {label:<16}: {len(panel):>7,} rows  (+{len(df.columns)-1} cols)")
    assert len(panel) == before, f"Row count changed after merging {label}!"

log.info(f"  Final panel: {len(panel):,} rows × {len(panel.columns)} columns")


# ── Step 3: Panel flags & tracking subset ──────────────────────────────────────
log.info("=" * 70)
log.info("STEP 3 — Panel flags & tracking sample")

# istracking==1 includes ALL re-contacted households (2017→2019 + 2015→2019).
# panel_15_17_19 narrows to the 3-wave balanced panel:
#   1. istracking==1  (was re-contacted in 2019)
#   2. hhid does NOT start with "2019"  (not a newly recruited 2019 household)
#   3. total_asset_15 is non-null  (confirmed to have 2015 wave data)
panel["panel_15_17_19"] = (
    (panel["istracking"] == 1) &
    (~panel["hhid"].astype(str).str.startswith("2019")) &
    (panel["total_asset_15"].notna())
).astype(int)

log.info(f"  istracking==1 (2017→2019 + 2015→2019): {(panel['istracking']==1).sum():,}")
log.info(f"  panel_15_17_19==1 (3-wave balanced):    {(panel['panel_15_17_19']==1).sum():,}")

log.info("  hhid prefix distribution (str[:4].value_counts()):")
prefix_counts = panel["hhid"].astype(str).str[:4].value_counts().sort_index()
for prefix, cnt in prefix_counts.items():
    log.info(f"    {prefix}  →  {cnt:,}")

panel_track = panel[panel["panel_15_17_19"] == 1].copy()
log.info(f"  master_panel_tracking rows (panel_15_17_19==1): {len(panel_track):,}")


# ── Step 4: Quality checks ───────────────────────────────────────────────────────
log.info("=" * 70)
log.info("STEP 4 — Quality checks")

def check_var(df, col, label=""):
    if col not in df.columns:
        log.warning(f"  {col}: NOT IN PANEL")
        return
    raw = df[col]
    s = pd.to_numeric(raw, errors="coerce")
    # If conversion yields all NaN but original column is non-null → string column
    if s.isna().all() and raw.notna().any():
        n_nonull = raw.notna().sum()
        miss_pct = raw.isna().mean() * 100
        log.info(
            f"  {col:<25} {label:<30} "
            f"miss={miss_pct:5.1f}%  [string]  "
            f"N={n_nonull:>6,}  sample={raw.dropna().iloc[0]!r}"
        )
        return
    miss_pct = s.isna().mean() * 100
    log.info(
        f"  {col:<25} {label:<30} "
        f"miss={miss_pct:5.1f}%  "
        f"median={s.median():>12.1f}  "
        f"mean={s.mean():>12.1f}  "
        f"N={s.notna().sum():>6,}"
    )

log.info("  Key outcome & shock variables:")
for col, lbl in [
    ("h5103",           "overall income-expenditure"),
    ("h5101",           "income up after tax reform"),
    ("h5102",           "consump up after tax reform"),
    ("h5104",           "income vs 2016"),
    ("h3117_3_mc",      "major illness shock"),
    ("h3117_4_mc",      "severe econ deterioration"),
    ("h3117_5_mc",      "windfall gain shock"),
    ("h3104",           "risk preference 2019"),
    ("h3104_17",        "risk preference 2017"),
    ("risk_15",         "risk preference 2015"),
]:
    check_var(panel, col, lbl)

log.info("  Income/asset variables:")
for col, lbl in [
    ("total_income_19", "total income 2019"),
    ("total_asset_19",  "total asset 2019"),
    ("total_income_17", "total income 2017"),
    ("total_asset_17",  "total asset 2017"),
    ("total_income_15", "total income 2015"),
    ("total_asset_15",  "total asset 2015"),
]:
    check_var(panel, col, lbl)

log.info("  Demographics (hh head):")
for col, lbl in [
    ("age_19",   "age 2019"),
    ("sex_19",   "sex 2019"),
    ("edu_19",   "education 2019"),
    ("age_17",   "age 2017"),
    ("age_15",   "age 2015"),
]:
    check_var(panel, col, lbl)

log.info("  Geography:")
for col, lbl in [
    ("rural",    "rural 2019"),
    ("prov",     "province 2019"),
    ("region",   "region 2019"),
]:
    check_var(panel, col, lbl)

# Summary
log.info("\n  ── Column list ──")
for i, c in enumerate(sorted(panel.columns)):
    log.info(f"    {i+1:>3}.  {c}")

# Overall missing rate
miss_summary = (panel.isna().mean() * 100).sort_values(ascending=False)
log.info("\n  ── Top 20 columns by missing rate ──")
for col, pct in miss_summary.head(20).items():
    log.info(f"    {col:<30} {pct:6.1f}% missing")

log.info(f"\n  Columns with <5% missing: "
         f"{(miss_summary < 5).sum()} / {len(miss_summary)}")


# ── Step 5: Save outputs ────────────────────────────────────────────────────────
log.info("=" * 70)
log.info("STEP 5 — Save outputs")

data_panel_dir = os.path.join(BASE, "Data-panel")
os.makedirs(data_panel_dir, exist_ok=True)

csv_full = os.path.join(data_panel_dir, "master_panel.csv")
csv_track = os.path.join(data_panel_dir, "master_panel_tracking.csv")
db_out = os.path.join(data_panel_dir, "master_panel.db")

panel.to_csv(csv_full, index=False, encoding="utf-8-sig")
log.info(f"  Saved: {csv_full}  ({len(panel):,} rows)")

panel_track.to_csv(csv_track, index=False, encoding="utf-8-sig")
log.info(f"  Saved: {csv_track}  ({len(panel_track):,} rows)")

conn_out = sqlite3.connect(db_out)
panel.to_sql("master_panel", conn_out, if_exists="replace", index=False)
panel_track.to_sql("master_panel_tracking", conn_out, if_exists="replace", index=False)
conn_out.close()
log.info(f"  Saved: {db_out}  (tables: master_panel, master_panel_tracking)")

log.info("=" * 70)
log.info("DONE")
