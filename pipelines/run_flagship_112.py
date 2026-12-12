"""
run_flagship_112.py
-------------------
Flagship-Only Training Pipeline for Model 112 (MAPS-Flagship):
Cross-Attention Tri-Branch + TokenFiLM + LesionMarginLoss (ArcFace) + 512-D Hypersphere.

Executes ONLY the Flagship model across 40X and 20X (skips all legacy/non-flagship models),
strictly offline-capable, with Windows keep-awake enabled and live logging to
D:/Project/flagship_112.log.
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
LOG_FILE = PROJECT_ROOT / "flagship_112.log"
SUMMARY_FILE = PROJECT_ROOT / "flagship_112_summary.json"
SCRIPT_112 = PROJECT_ROOT / "models" / "112_maps_flagship_cross_attn" / "train_model112.py"

MANIFEST_40X = Path(r"E:\OSCC_Dataset\manifest_40X.csv")
MANIFEST_20X = Path(r"E:\OSCC_Dataset\manifest_20X.csv")


def prevent_windows_sleep(enable: bool = True):
    try:
        ES_CONTINUOUS = 0x80000000
        ES_SYSTEM_REQUIRED = 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState((ES_CONTINUOUS | ES_SYSTEM_REQUIRED) if enable else ES_CONTINUOUS)
    except Exception:
        pass


def log(msg: str):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def run_flagship_zoom(zoom: str, manifest: Path, epochs: int, batch_size: int, num_workers: int) -> dict:
    log("=" * 74)
    log(f"STARTING FLAGSHIP STAGE: Model_112_MAPS_{zoom} (bs={batch_size}, workers={num_workers}, OFFLINE=1)")
    log("=" * 74)
    t0 = time.time()

    env = os.environ.copy()
    env["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"

    cmd = [
        str(PYTHON_EXE), "-u", str(SCRIPT_112),
        "--manifest", str(manifest),
        "--save_tag", zoom,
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

    metrics_path = SCRIPT_112.parent / f"model112_{zoom}_metrics.json"
    res = {"stage": f"Model_112_MAPS_{zoom}", "returncode": rc, "duration_minutes": round(dur_min, 2)}
    if rc == 0 and metrics_path.exists():
        m = json.loads(metrics_path.read_text(encoding="utf-8"))
        res["accuracy"] = m.get("accuracy")
        res["macro_f1"] = m.get("macro_f1")
        res["best_epoch"] = m.get("best_epoch")
        log(f"COMPLETED Model_112_MAPS_{zoom} | Acc: {m.get('accuracy', 0)*100:.2f}% | F1: {m.get('macro_f1', 0):.4f} | {dur_min:.1f} min")
    else:
        log(f"FAILED Model_112_MAPS_{zoom} (exit code {rc}) after {dur_min:.1f} min")
    return res


def main():
    parser = argparse.ArgumentParser(description="Flagship-Only Training Pipeline (Model 112 MAPSNet)")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--zooms", type=str, nargs="+", choices=["40X", "20X"], default=["40X", "20X"])
    args = parser.parse_args()

    prevent_windows_sleep(True)
    summary = []
    try:
        for zoom in args.zooms:
            manifest = MANIFEST_40X if zoom == "40X" else MANIFEST_20X
            res = run_flagship_zoom(zoom, manifest, args.epochs, args.batch_size, args.num_workers)
            summary.append(res)
            SUMMARY_FILE.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    finally:
        prevent_windows_sleep(False)

    log("=" * 74)
    log("FLAGSHIP PIPELINE COMPLETE")
    for r in summary:
        log(f"  {r['stage']}: rc={r['returncode']} | Acc={r.get('accuracy')} | F1={r.get('macro_f1')} | {r['duration_minutes']}m")


if __name__ == "__main__":
    main()
