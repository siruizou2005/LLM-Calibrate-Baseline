"""
Multi-model comparison runner for 2D LLM pipeline.

Step 1 (sampling) is shared — reads from the standard outputs/2D/LLM/b3a_2d_sample.csv.
Steps 2, 3, 4 are run independently for each model and saved to:
  outputs/2D/LLM/model_comparison/{model_name}/

Usage:
  # Sequential
  python3 code/2D/LLM/run_model_comparison.py

  # Parallel (all 8 models simultaneously, logs to model_comparison/logs/)
  python3 code/2D/LLM/run_model_comparison.py --parallel

  # Subset
  python3 code/2D/LLM/run_model_comparison.py --models gpt-4o-mini deepseek-chat

  # Single model mode (called internally by --parallel)
  python3 code/2D/LLM/run_model_comparison.py --single-model gemini-2.5-flash

  # Skip already-completed models
  python3 code/2D/LLM/run_model_comparison.py --parallel --skip-existing
"""

import os
import sys
import argparse
import traceback
import shutil
import subprocess
import time

BASE      = "/Users/zousirui/Desktop/LLM-Calibrate"
COMP_ROOT = f"{BASE}/outputs/2D/LLM/model_comparison"
LOG_DIR   = f"{COMP_ROOT}/logs"
SHARED_SAMPLE = f"{BASE}/outputs/2D/LLM/b3a_2d_sample.csv"

MODELS = [
    "gemini-3-flash-preview",
    "gemini-2.5-flash",
    "gemini-2.5-pro",
    "claude-sonnet-4-6",
    "claude-haiku-4-5-20251001",
    "gpt-4.1",
    "gpt-4o-mini",
    "deepseek-chat",
]


# ── helpers ───────────────────────────────────────────────────────────────────

def safe_name(model_name):
    return model_name.replace("/", "_").replace(":", "_")


def patch_and_exec(script_path, patches):
    code = open(script_path).read()
    for old, new in patches.items():
        if old not in code:
            print(f"  [WARN] patch target not found: {repr(old)}")
        code = code.replace(old, new)
    exec(compile(code, script_path, "exec"), {"__name__": "__main__", "__file__": script_path})


def is_done(model_name):
    d = f"{COMP_ROOT}/{safe_name(model_name)}"
    return (os.path.exists(f"{d}/b3a_2d_predictions.csv") and
            os.path.exists(f"{d}/b3a_2d_t2_consumption.csv") and
            os.path.exists(f"{d}/table_b3a_2d_full_comparison.csv"))


# ── single-model runner (called in-process or as subprocess) ──────────────────

def run_single(model_name, skip_existing=False):
    out_dir = f"{COMP_ROOT}/{safe_name(model_name)}"
    os.makedirs(out_dir, exist_ok=True)

    dest_sample = f"{out_dir}/b3a_2d_sample.csv"
    if not os.path.exists(dest_sample):
        shutil.copy(SHARED_SAMPLE, dest_sample)

    patches = {
        'OUT  = f"{BASE}/outputs/2D/LLM"':        f'OUT  = "{out_dir}"',
        'REUSE_EXISTING_RAW = True':               'REUSE_EXISTING_RAW = False',
        'MODEL_NAME = "gemini-3-flash-preview"':   f'MODEL_NAME = "{model_name}"',
    }

    # Task 1
    if skip_existing and os.path.exists(f"{out_dir}/b3a_2d_predictions.csv"):
        print(f"  [SKIP] Task1 exists for {model_name}")
    else:
        print(f"\n>>> Task1: perception  ({model_name})")
        patch_and_exec(f"{BASE}/code/2D/LLM/b3a_2d_02_task1_perception.py", patches)

    # Task 2
    if skip_existing and os.path.exists(f"{out_dir}/b3a_2d_t2_consumption.csv"):
        print(f"  [SKIP] Task2 exists for {model_name}")
    else:
        print(f"\n>>> Task2: consumption ({model_name})")
        patch_and_exec(f"{BASE}/code/2D/LLM/b3a_2d_03_task2_consumption.py", patches)

    # Full comparison
    print(f"\n>>> Full comparison    ({model_name})")
    patch_and_exec(
        f"{BASE}/code/2D/LLM/b3a_2d_04_full_comparison.py",
        {'OUT  = f"{BASE}/outputs/2D/LLM"': f'OUT  = "{out_dir}"'},
    )

    print(f"\n✓ {model_name} done -> {out_dir}")


# ── parallel launcher ─────────────────────────────────────────────────────────

def run_parallel(models, skip_existing=False):
    os.makedirs(LOG_DIR, exist_ok=True)
    script = os.path.abspath(__file__)

    procs = {}
    for model in models:
        if skip_existing and is_done(model):
            print(f"  [SKIP] {model} already complete")
            continue

        log_path = f"{LOG_DIR}/{safe_name(model)}.log"
        log_f    = open(log_path, "w")
        cmd = [sys.executable, script, "--single-model", model]
        if skip_existing:
            cmd.append("--skip-existing")

        proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT)
        procs[model] = (proc, log_path, log_f)
        print(f"  Started: {model:<35} PID={proc.pid}  log={log_path}")

    if not procs:
        print("Nothing to run.")
        return {}

    print(f"\nRunning {len(procs)} models in parallel. Polling every 30s...\n")

    done    = {}
    pending = dict(procs)
    while pending:
        time.sleep(30)
        finished = []
        for model, (proc, log_path, log_f) in pending.items():
            rc = proc.poll()
            if rc is not None:
                log_f.close()
                status = "ok" if rc == 0 else f"ERROR (rc={rc})"
                done[model]  = status
                finished.append(model)
                icon = "✓" if rc == 0 else "✗"
                print(f"  {icon} {model:<35} {status}")
        for m in finished:
            del pending[m]
        if pending:
            print(f"  ... waiting on {list(pending.keys())}")

    return done


# ── sequential runner ─────────────────────────────────────────────────────────

def run_sequential(models, skip_existing=False):
    results = {}
    for model in models:
        print(f"\n{'='*60}\nMODEL: {model}\n{'='*60}")
        if skip_existing and is_done(model):
            print(f"  [SKIP] already complete")
            results[model] = "skipped"
            continue
        try:
            run_single(model, skip_existing)
            results[model] = "ok"
        except Exception as e:
            traceback.print_exc()
            results[model] = f"ERROR: {e}"
    return results


# ── main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models",       nargs="+", default=None)
    parser.add_argument("--parallel",     action="store_true")
    parser.add_argument("--skip-existing",action="store_true")
    parser.add_argument("--single-model", default=None,
                        help="Run exactly one model (used internally by --parallel)")
    args = parser.parse_args()

    # Internal single-model mode (spawned as subprocess by --parallel)
    if args.single_model:
        run_single(args.single_model, skip_existing=args.skip_existing)
        return

    models = args.models if args.models else MODELS
    print(f"Models: {models}")
    print(f"Output: {COMP_ROOT}\n")

    if args.parallel:
        results = run_parallel(models, skip_existing=args.skip_existing)
    else:
        results = run_sequential(models, skip_existing=args.skip_existing)

    print(f"\n{'='*60}\nSUMMARY\n{'='*60}")
    for model, status in results.items():
        icon = "✓" if status in ("ok", "skipped") else "✗"
        print(f"  {icon} {model:<35} {status}")


if __name__ == "__main__":
    main()
