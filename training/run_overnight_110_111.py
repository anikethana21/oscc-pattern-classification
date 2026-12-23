"""
run_overnight_110_111.py
------------------------
Autonomous Offline-Capable Overnight Training Suite (Models 110, 111 Cross-Attention, & 104.4).

Optimized for Max Safe GPU Utilization on 8 GB RTX 4070 Laptop GPU:
  - batch_size = 8, num_workers = 4, GPU-batched 16-crops, AMP + TF32 (~5.6 GB VRAM, ~12.5-13 tiles/s)
  - 100% Offline Mode (HF_HUB_OFFLINE=1, TRANSFORMERS_OFFLINE=1) - runs with or without Internet

Execution Order (10 epochs default per stage):
  Stage 1: Model 110 (Gated Tri-Branch + 512-D Hypersphere)   -> 20X
  Stage 2: Model 110 (Gated Tri-Branch + 512-D Hypersphere)   -> 40X
  Stage 3: Model 111 (Cross-Attention  + 512-D Hypersphere)   -> 20X
  Stage 4: Model 111 (Cross-Attention  + 512-D Hypersphere)   -> 40X
  Stage 5: Model 104.4 (7-Class Gated Tri-Branch Refreshed)   -> new20X
  Stage 6: Model 104.4 (7-Class Gated Tri-Branch Refreshed)   -> new40X

Logs live to D:/Project/overnight_110_111_104.log
Final scorecard -> D:/Project/overnight_master_summary.json
"""

import os
import json
import time
import ctypes
import argparse
import subprocess
from pathlib import Path

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PYTHON_EXE = Path(r"D:\Project\venv\Scripts\python.exe")
LOG_FILE = PROJECT_ROOT / "overnight_110_111_104.log"
SUMMARY_FILE = PROJECT_ROOT / "overnight_master_summary.json"

SCRIPT_110 = PROJECT_ROOT / "models" / "110_unified_cluster_classifier" / "train_model110.py"
SCRIPT_111 = PROJECT_ROOT / "models" / "111_cross_attention_cluster_classifier" / "train_model111.py"
SCRIPT_104 = PROJECT_ROOT / "models" / "104.4_tri_branch_wsi_7class" / "train_model104_4.py"

MANIFEST_20X = Path(r"E:\OSCC_Dataset\manifest_20X.csv")
MANIFEST_40X = Path(r"E:\OSCC_Dataset\manifest_40X.csv")


def log(msg: str):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def run_stage(
    name: str,
    model_prefix: str,
    script: Path,
    manifest: Path,
    tag: str,
    epochs: int,
    batch_size: int,
    num_workers: int,
) -> dict:
    log("=" * 74)
    log(f"STARTING STAGE: {name} (bs={batch_size}, workers={num_workers}, OFFLINE=1)")
    log("=" * 74)
    t0 = time.time()

    env = os.environ.copy()
    env["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"

    cmd = [
        str(PYTHON_EXE),
        "-u",
        str(script),
        "--manifest", str(manifest),
        "--save_tag", tag,
        "--epochs", str(epochs),
        "--batch_size", str(batch_size),
        "--num_workers", str(num_workers),
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)
    for line in iter(proc.stdout.readline, ""):
        clean = line.rstrip()
        if clean:
            log(clean)
    proc.stdout.close()
    rc = proc.wait()
    dur_min = (time.time() - t0) / 60.0

    metrics_path = script.parent / f"{model_prefix}_{tag}_metrics.json"
    result = {"stage": name, "returncode": rc, "duration_minutes": round(dur_min, 2)}
    if rc == 0 and metrics_path.exists():
        m = json.loads(metrics_path.read_text(encoding="utf-8"))
        result["accuracy"] = m.get("accuracy")
        result["macro_f1"] = m.get("macro_f1")
        result["best_epoch"] = m.get("best_epoch")
        log(f"COMPLETED {name} | Acc: {m.get('accuracy', 0)*100:.2f}% | F1: {m.get('macro_f1', 0):.4f} | {dur_min:.1f} min")
    else:
        log(f"FAILED {name} (exit code {rc}) after {dur_min:.1f} min")
    return result


def prevent_windows_sleep(enable: bool = True):
    """Uses Win32 SetThreadExecutionState so Windows stays awake offline while plugged in."""
    try:
        ES_CONTINUOUS = 0x80000000
        ES_SYSTEM_REQUIRED = 0x00000001
        flags = (ES_CONTINUOUS | ES_SYSTEM_REQUIRED) if enable else ES_CONTINUOUS
        ctypes.windll.kernel32.SetThreadExecutionState(flags)
    except Exception:
        pass


def main():
    parser = argparse.ArgumentParser(description="Autonomous Offline Overnight Runner (Models 110, 111 & 104.4)")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--models", type=str, nargs="+", choices=["110", "111", "104.4"], default=["110", "111", "104.4"])
    parser.add_argument("--zooms", type=str, nargs="+", choices=["20X", "40X"], default=["20X", "40X"])
    parser.add_argument("--max_hours", type=float, default=24.0, help="Total time budget across all stages")
    args = parser.parse_args()

    prevent_windows_sleep(True)
    try:
        _run_all(args)
    finally:
        prevent_windows_sleep(False)


def _run_all(args):

    log("==========================================================================")
    log(f"  AUTONOMOUS OFFLINE SUITE | Models: {args.models} | Zooms: {args.zooms}")
    log(f"  Epochs: {args.epochs} | Batch: {args.batch_size} | Workers: {args.num_workers}")
    log("==========================================================================")

    stages = []
    if "110" in args.models:
        for z in args.zooms:
            stages.append((f"Model_110_{z}", "model110", SCRIPT_110, MANIFEST_20X if z == "20X" else MANIFEST_40X, z, False))
    if "111" in args.models:
        for z in args.zooms:
            stages.append((f"Model_111_{z}", "model111", SCRIPT_111, MANIFEST_20X if z == "20X" else MANIFEST_40X, z, False))
    if "104.4" in args.models:
        for z in args.zooms:
            stages.append((f"Model_104_4_new{z}", "model104_4", SCRIPT_104, MANIFEST_20X if z == "20X" else MANIFEST_40X, f"new{z}", True))

    summary = []
    overall_start = time.time()
    for name, prefix, script, manifest, tag, is_optional_followup in stages:
        elapsed_hrs = (time.time() - overall_start) / 3600.0
        if is_optional_followup and elapsed_hrs >= args.max_hours:
            log(f"SKIPPING {name}: time budget ({args.max_hours:.1f}h) reached (elapsed {elapsed_hrs:.2f}h).")
            summary.append({"stage": name, "returncode": -1, "skipped": True, "reason": "time_budget"})
            continue

        res = run_stage(
            name=name,
            model_prefix=prefix,
            script=script,
            manifest=manifest,
            tag=tag,
            epochs=args.epochs,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
        )
        summary.append(res)
        SUMMARY_FILE.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    total_hrs = (time.time() - overall_start) / 3600.0
    log("=" * 74)
    log(f"ALL QUEUED STAGES FINISHED IN {total_hrs:.2f} HOURS")
    for r in summary:
        log(f"  {r['stage']}: rc={r['returncode']} | Acc={r.get('accuracy')} | F1={r.get('macro_f1')} | {r.get('duration_minutes', 0)} min")
    log(f"Master Summary -> {SUMMARY_FILE}")


if __name__ == "__main__":
    main()
