r"""
run_overnight_122.py
--------------------
Foolproof Offline Overnight Orchestrator for Model 122 (MAPS-Flagship 3-Split):
  1. Verifies/builds 80% Train / 10% Val / 10% Locked Test manifests (40X & 20X).
  2. Trains Model 122 (40X) on RTX 4070 + calibrates OOD on Val + 1-shot Locked Test eval.
  3. Trains Model 122 (20X) on RTX 4070 + calibrates OOD on Val + 1-shot Locked Test eval.
  4. Automatically generates the publication .docx Paper/Report to Desktop & reports\docx.

Safe with ZERO internet (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`).
Keeps Windows awake via `SetThreadExecutionState` while running.
"""

import os
import json
import time
import ctypes
import shutil
import argparse
import subprocess
from pathlib import Path

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["MPLBACKEND"] = "Agg"
os.environ["PYTHONUNBUFFERED"] = "1"

PROJECT_ROOT = Path(__file__).resolve().parent.parent
VENV_PY = Path(r"D:\Project\venv\Scripts\python.exe")
DOCX_PY = Path(r"C:\Users\anike\anaconda3\python.exe")
if not DOCX_PY.exists():
    DOCX_PY = Path(shutil.which("python") or str(VENV_PY))

LOG_FILE = PROJECT_ROOT / "overnight_122.log"
SUMMARY_FILE = PROJECT_ROOT / "overnight_122_summary.json"

M122_DIR = PROJECT_ROOT / "models" / "122_maps_flagship_3split"
PREP_SCRIPT = M122_DIR / "prepare_3way_manifests.py"
TRAIN_SCRIPT = M122_DIR / "train_model122.py"
DOCX_SCRIPT = PROJECT_ROOT / "reports" / "docx" / "build_paper_122_docx.py"

MANIFEST_40X = Path(r"E:\OSCC_Dataset\manifest_40X_122_3split.csv")
MANIFEST_20X = Path(r"E:\OSCC_Dataset\manifest_20X_122_3split.csv")


def prevent_windows_sleep(enable: bool = True):
    try:
        ES_CONTINUOUS = 0x80000000
        ES_SYSTEM_REQUIRED = 0x00000001
        flags = (ES_CONTINUOUS | ES_SYSTEM_REQUIRED) if enable else ES_CONTINUOUS
        ctypes.windll.kernel32.SetThreadExecutionState(flags)
    except Exception:
        pass


def log(msg: str):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def run_streamed(cmd: list[str]) -> int:
    env = os.environ.copy()
    env["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    env["MPLBACKEND"] = "Agg"
    env["PYTHONUNBUFFERED"] = "1"
    env.pop("PYTORCH_CUDA_ALLOC_CONF", None)

    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)
    for raw in iter(proc.stdout.readline, ""):
        clean = raw.rstrip()
        if clean:
            log(clean)
    proc.stdout.close()
    return proc.wait()


def run_zoom_stage(zoom: str, manifest: Path, epochs: int, batch_size: int, num_workers: int, skip_done: bool) -> dict:
    metrics_file = M122_DIR / f"model122_{zoom}_metrics.json"
    if skip_done and metrics_file.exists():
        m = json.loads(metrics_file.read_text(encoding="utf-8"))
        log(f"[SKIP] {metrics_file} already exists (Test Acc={m['test_accuracy']*100:.2f}%, F1={m['test_macro_f1']:.4f}).")
        return {
            "stage": f"Model_122_{zoom}",
            "returncode": 0,
            "skipped": True,
            "val_accuracy": m["val_accuracy"],
            "val_macro_f1": m["val_macro_f1"],
            "test_accuracy": m["test_accuracy"],
            "test_macro_f1": m["test_macro_f1"],
            "best_epoch": m["best_epoch"],
            "duration_minutes": m["duration_minutes"],
        }

    log("=" * 78)
    log(f"STARTING OVERNIGHT STAGE: Model_122_{zoom} (epochs={epochs}, bs={batch_size}, workers={num_workers}, OFFLINE=1)")
    log("=" * 78)
    t0 = time.time()
    rc = run_streamed([
        str(VENV_PY), "-u", str(TRAIN_SCRIPT),
        "--manifest", str(manifest),
        "--save_tag", zoom,
        "--epochs", str(epochs),
        "--batch_size", str(batch_size),
        "--num_workers", str(num_workers),
    ])
    dur = (time.time() - t0) / 60.0
    entry = {"stage": f"Model_122_{zoom}", "returncode": rc, "duration_minutes": round(dur, 2)}
    if metrics_file.exists():
        m = json.loads(metrics_file.read_text(encoding="utf-8"))
        entry.update({
            "val_accuracy": m["val_accuracy"],
            "val_macro_f1": m["val_macro_f1"],
            "test_accuracy": m["test_accuracy"],
            "test_macro_f1": m["test_macro_f1"],
            "best_epoch": m["best_epoch"],
        })
    log(f"FINISHED STAGE: Model_122_{zoom} | rc={rc} | elapsed={dur:.2f} min")
    return entry


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--skip_done", action="store_true", help="Skip a zoom stage if metrics JSON already exists")
    args = parser.parse_args()

    LOG_FILE.write_text("", encoding="utf-8")
    prevent_windows_sleep(True)
    summary = {"started_at": time.strftime("%Y-%m-%d %H:%M:%S"), "stages": [], "docx_status": "pending"}

    try:
        log("PRECHECK: Verifying offline 80/10/10 manifests...")
        if not MANIFEST_40X.exists() or not MANIFEST_20X.exists():
            rc_p = run_streamed([str(VENV_PY), "-u", str(PREP_SCRIPT)])
            if rc_p != 0:
                raise RuntimeError(f"Manifest preparation failed with code {rc_p}")
        else:
            log(f"Found 3-split manifests:\n  - {MANIFEST_40X}\n  - {MANIFEST_20X}")

        for zoom, manifest in [("40X", MANIFEST_40X), ("20X", MANIFEST_20X)]:
            res = run_zoom_stage(zoom, manifest, args.epochs, args.batch_size, args.num_workers, args.skip_done)
            summary["stages"].append(res)
            SUMMARY_FILE.write_text(json.dumps(summary, indent=2), encoding="utf-8")

        # Generate Automated Technical Paper & Report DOCX
        log("=" * 78)
        log("STAGE 3: Generating Model 122 Research Paper & Validation Report (.docx)...")
        log("=" * 78)
        rc_doc = run_streamed([str(DOCX_PY), "-u", str(DOCX_SCRIPT)])
        summary["docx_status"] = "ok" if rc_doc == 0 else f"failed_rc_{rc_doc}"
        summary["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        SUMMARY_FILE.write_text(json.dumps(summary, indent=2), encoding="utf-8")

        log("=" * 78)
        log(f"ALL OVERNIGHT MODEL 122 TASKS FINISHED | docx={summary['docx_status']} | summary={SUMMARY_FILE}")
        log("=" * 78)
    finally:
        prevent_windows_sleep(False)


if __name__ == "__main__":
    main()
