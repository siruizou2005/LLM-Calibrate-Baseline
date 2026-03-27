"""
Run the 9-model comparison sequentially.

Groups:
  1. gemini-3-flash-preview  EN  (re-run baseline in English)
  2. gemini-2.5-flash        EN
  3. gemini-2.5-pro          EN
  4. claude-sonnet-4-6       EN
  5. claude-haiku-4-5-20251001 EN
  6. gpt-4.1                 EN
  7. gpt-4o-mini             EN
  8. deepseek-chat           EN
  9. deepseek-chat           CN  (Chinese prompt special group)

Usage:
    python run_all.py            # run all 9
    python run_all.py --start 3  # resume from group 3
"""

import subprocess, sys, time, argparse

GROUPS = [
    ("gemini-3-flash-preview",    "en"),
    ("gemini-2.5-flash",          "en"),
    ("gemini-2.5-pro",            "en"),
    ("claude-sonnet-4-6",         "en"),
    ("claude-haiku-4-5-20251001", "en"),
    ("gpt-4.1",                   "en"),
    ("gpt-4o-mini",               "en"),
    ("deepseek-chat",             "en"),
    ("deepseek-chat",             "cn"),
]

parser = argparse.ArgumentParser()
parser.add_argument("--start", type=int, default=1, help="Start from group N (1-indexed)")
args = parser.parse_args()

PIPELINE = "code/2B/model_compare/pipeline.py"

for i, (model, lang) in enumerate(GROUPS, start=1):
    if i < args.start:
        continue
    print(f"\n{'#'*60}")
    print(f"# Group {i}/{len(GROUPS)}: {model} [{lang}]")
    print(f"{'#'*60}")
    t0 = time.time()
    result = subprocess.run(
        [sys.executable, PIPELINE, "--model", model, "--lang", lang],
        capture_output=False,
    )
    elapsed = time.time() - t0
    status = "OK" if result.returncode == 0 else f"FAILED (code {result.returncode})"
    print(f"\n>>> Group {i} {status} | {elapsed/60:.1f} min")
    if result.returncode != 0:
        print(">>> Stopping due to error. Re-run with --start", i)
        sys.exit(1)

print(f"\n{'='*60}")
print("All 9 groups complete.")
print("Results in: outputs/2B/model_compare/")
