"""
run_overnight_127_1.py
----------------------
Fully offline overnight orchestrator for OSCC Model 127.1 (40X & 20X).
Exact Model 127 setup with Early Stopping patience changed from 5 -> 2:
  - Monitor: 0.55*ValAcc + 0.45*ValMacroF1 (mode='max')
  - patience=2, MaxEpochs=12, BS=4, GradAccum=2
  - Prevents Windows sleep while running
  - Copies figures and builds OSCC_Model_127_1_DualScale_Patience2_Report.docx on completion
"""

import os
import json
import time
import shutil
import ctypes
import argparse
import subprocess
from pathlib import Path
from datetime import datetime

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("PYTHONUNBUFFERED", "1")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
VENV_PY = Path(r"D:\Project\venv\Scripts\python.exe")
DOCX_PY = Path(r"C:\Users\anike\anaconda3\python.exe")
M127_1_DIR = PROJECT_ROOT / "models" / "127.1_dual_scale_val_loss"
TRAINER = M127_1_DIR / "train_model127_1.py"
DOCX_BUILDER = PROJECT_ROOT / "reports" / "docx" / "build_report_127_1_docx.py"
FIG_DIR = PROJECT_ROOT / "reports" / "figures"
DESK_CHARTS = Path(r"C:\Users\anike\Desktop\OSCC_Pattern_Classification\03_Diagrams_and_Confusion_Matrices")
LOG_FILE = PROJECT_ROOT / "overnight_127_1.log"
SUMMARY_JSON = PROJECT_ROOT / "overnight_127_1_summary.json"

STAGES = [
    {"name": "Model_127_1_40X", "zoom": "40X", "bs": 4, "accum": 2, "epochs": 12, "patience": 2},
    {"name": "Model_127_1_20X", "zoom": "20X", "bs": 4, "accum": 2, "epochs": 12, "patience": 2},
]


def prevent_windows_sleep(enable: bool = True):
    try:
        ES_CONTINUOUS = 0x80000000
        ES_SYSTEM_REQUIRED = 0x00000001
        ES_DISPLAY_REQUIRED = 0x00000002
        if enable:
            ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED)
        else:
            ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS)
    except Exception:
        pass


def log_line(msg: str, log_fp):
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    log_fp.write(line + "\n")
    log_fp.flush()


def stage_is_complete(zoom: str) -> bool:
    out_dir = M127_1_DIR / f"outputs_model127_1_{zoom}"
    mfile = out_dir / f"model127_1_{zoom}_metrics.json"
    ckpt = out_dir / "weights" / f"model127_1_{zoom}_best.pt"
    if not (mfile.exists() and ckpt.exists()):
        return False
    try:
        data = json.loads(mfile.read_text(encoding="utf-8"))
        return not bool(data.get("dry_run", True))
    except Exception:
        return False


def run_streamed(cmd: list[str], env: dict, log_fp) -> int:
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=env,
        cwd=str(PROJECT_ROOT),
    )
    assert proc.stdout is not None
    for raw in proc.stdout:
        line = raw.rstrip("\r\n")
        print(line, flush=True)
        log_fp.write(line + "\n")
        log_fp.flush()
    return proc.wait()


def copy_stage_figures(zoom: str):
    out_dir = M127_1_DIR / f"outputs_model127_1_{zoom}"
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for fname in [
        f"loss_vs_epochs_model127_1_{zoom}.png",
        f"accuracy_vs_epochs_model127_1_{zoom}.png",
        f"confusion_matrix_model127_1_{zoom}_test.png",
    ]:
        src = out_dir / fname
        if src.exists():
            shutil.copy2(src, FIG_DIR / fname)
            if DESK_CHARTS.exists():
                shutil.copy2(src, DESK_CHARTS / fname)


def main():
    parser = argparse.ArgumentParser(description="Offline Overnight Runner for OSCC Model 127.1")
    parser.add_argument("--skip_done", action="store_true")
    args = parser.parse_args()

    prevent_windows_sleep(True)
    env = os.environ.copy()
    env.update({
        "KMP_DUPLICATE_LIB_OK": "TRUE",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "MPLBACKEND": "Agg",
        "PYTHONUNBUFFERED": "1",
    })

    run_records = []
    start_all = time.time()

    with open(LOG_FILE, "a", encoding="utf-8") as log_fp:
        log_line("=" * 76, log_fp)
        log_line("STARTING OFFLINE OVERNIGHT RUN: OSCC MODEL 127.1 (Model 127 config, EarlyStopping patience=2)", log_fp)
        log_line(f"Python GPU Env: {VENV_PY} | Skip Done: {args.skip_done}", log_fp)
        log_line("=" * 76, log_fp)

        for st in STAGES:
            name, zoom = st["name"], st["zoom"]
            if args.skip_done and stage_is_complete(zoom):
                log_line(f"[SKIP] {name} already has completed real training weights & metrics.", log_fp)
                copy_stage_figures(zoom)
                run_records.append({"stage": name, "status": "skipped", "returncode": 0, "elapsed_min": 0.0})
                continue

            log_line("-" * 76, log_fp)
            log_line(
                f"LAUNCHING {name} (epochs={st['epochs']}, patience={st['patience']}, bs={st['bs']}, accum={st['accum']})",
                log_fp,
            )
            t0 = time.time()
            cmd = [
                str(VENV_PY),
                str(TRAINER),
                "--save_tag", zoom,
                "--epochs", str(st["epochs"]),
                "--patience", str(st["patience"]),
                "--batch_size", str(st["bs"]),
                "--grad_accum", str(st["accum"]),
                "--workers", "4",
            ]
            rc = run_streamed(cmd, env, log_fp)
            dt_min = round((time.time() - t0) / 60.0, 2)
            status = "done" if rc == 0 else "failed"
            log_line(f"FINISHED {name} -> rc={rc} ({status}) in {dt_min} min", log_fp)
            if rc == 0:
                copy_stage_figures(zoom)
            run_records.append({"stage": name, "status": status, "returncode": rc, "elapsed_min": dt_min})

        log_line("-" * 76, log_fp)
        log_line("GENERATING MODEL 127.1 DOCX REPORT...", log_fp)
        docx_rc = run_streamed([str(DOCX_PY), str(DOCX_BUILDER)], env, log_fp)
        log_line(f"DOCX BUILDER FINISHED -> rc={docx_rc}", log_fp)

        total_min = round((time.time() - start_all) / 60.0, 2)
        summary = {
            "completed_at": datetime.now().isoformat(),
            "total_elapsed_min": total_min,
            "stages": run_records,
            "docx_returncode": docx_rc,
            "log_file": str(LOG_FILE),
        }
        SUMMARY_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        log_line(f"OVERNIGHT 127.1 COMPLETE in {total_min} min. Summary -> {SUMMARY_JSON}", log_fp)

    prevent_windows_sleep(False)


if __name__ == "__main__":
    main()
