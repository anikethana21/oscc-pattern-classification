"""
run_overnight_127_2.py
----------------------
Fully offline Pause/Resume orchestrator for OSCC Model 127.2 (40X & 20X).
Configuration:
  - Monitor: 0.55*ValAcc + 0.45*ValMacroF1 (mode='max')
  - MaxEpochs=10, Patience=3, MinEpochs=6 (earliest stop Ep 9, latest Ep 10)
  - BS=4, GradAccum=2
  - True Pause/Resume via weights/last_checkpoint.pt and PAUSE_127_2.txt (exit code 42)
  - Prevents Windows sleep while running
  - Copies figures and builds OSCC_Model_127_2_DualScale_Patience3_Report.docx on completion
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
M127_2_DIR = PROJECT_ROOT / "models" / "127.2_dual_scale_p3"
TRAINER = M127_2_DIR / "train_model127_2.py"
DOCX_BUILDER = PROJECT_ROOT / "results" / "reports" / "docx" / "build_report_127_2_docx.py"
FIG_DIR = PROJECT_ROOT / "results" / "reports" / "figures"
DESK_CHARTS = Path(r"C:\Users\anike\Desktop\OSCC_Pattern_Classification\03_Diagrams_and_Confusion_Matrices")
LOG_FILE = PROJECT_ROOT / "overnight_127_2.log"
SUMMARY_DIR = PROJECT_ROOT / "results" / "metrics_summaries"
SUMMARY_JSON = SUMMARY_DIR / "overnight_127_2_summary.json"
PAUSE_FLAG_FILES = [PROJECT_ROOT / "PAUSE_127_2.txt", PROJECT_ROOT / "PAUSE_127_2"]
PAUSE_EXIT_CODE = 42

STAGES = [
    {"name": "Model_127_2_40X", "zoom": "40X", "bs": 4, "accum": 2, "epochs": 10, "patience": 3, "min_epochs": 6},
    {"name": "Model_127_2_20X", "zoom": "20X", "bs": 4, "accum": 2, "epochs": 10, "patience": 3, "min_epochs": 6},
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
    out_dir = M127_2_DIR / f"outputs_model127_2_{zoom}"
    mfile = out_dir / f"model127_2_{zoom}_metrics.json"
    ckpt = out_dir / "weights" / f"model127_2_{zoom}_best.pt"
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
    out_dir = M127_2_DIR / f"outputs_model127_2_{zoom}"
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for fname in [
        f"loss_vs_epochs_model127_2_{zoom}.png",
        f"accuracy_vs_epochs_model127_2_{zoom}.png",
        f"confusion_matrix_model127_2_{zoom}_test.png",
    ]:
        src = out_dir / fname
        if src.exists():
            shutil.copy2(src, FIG_DIR / fname)
            if DESK_CHARTS.exists():
                shutil.copy2(src, DESK_CHARTS / fname)


def main():
    parser = argparse.ArgumentParser(description="Offline Pause/Resume Runner for OSCC Model 127.2")
    parser.add_argument("--skip_done", action="store_true")
    parser.add_argument("--auto_resume", action="store_true", default=True)
    parser.add_argument("--no_auto_resume", action="store_true")
    parser.add_argument("--workers", type=int, default=0 if os.name == "nt" else 4)
    args = parser.parse_args()
    use_auto_resume = args.auto_resume and not args.no_auto_resume

    for p in PAUSE_FLAG_FILES:
        if p.exists():
            try:
                p.unlink()
            except Exception:
                pass

    SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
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
    paused_early = False

    with open(LOG_FILE, "a", encoding="utf-8") as log_fp:
        log_line("=" * 76, log_fp)
        log_line("STARTING OFFLINE RUN: OSCC MODEL 127.2 (epochs=10, patience=3, min_epochs=6, Pause/Resume enabled)", log_fp)
        log_line(f"Python GPU Env: {VENV_PY} | Skip Done: {args.skip_done} | Auto Resume: {use_auto_resume}", log_fp)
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
                f"LAUNCHING {name} (epochs={st['epochs']}, patience={st['patience']}, min_epochs={st['min_epochs']}, bs={st['bs']}, accum={st['accum']})",
                log_fp,
            )
            t0 = time.time()
            cmd = [
                str(VENV_PY),
                str(TRAINER),
                "--save_tag", zoom,
                "--epochs", str(st["epochs"]),
                "--patience", str(st["patience"]),
                "--min_epochs", str(st["min_epochs"]),
                "--batch_size", str(st["bs"]),
                "--grad_accum", str(st["accum"]),
                "--workers", str(args.workers),
            ]
            if use_auto_resume:
                cmd.append("--auto_resume")

            rc = run_streamed(cmd, env, log_fp)
            dt_min = round((time.time() - t0) / 60.0, 2)

            if rc == PAUSE_EXIT_CODE:
                log_line(f"PAUSED {name} cleanly after {dt_min} min (rc={rc}). Checkpoint saved; run LAUNCH_OVERNIGHT_127_2.bat to resume.", log_fp)
                run_records.append({"stage": name, "status": "paused", "returncode": rc, "elapsed_min": dt_min})
                paused_early = True
                break

            status = "done" if rc == 0 else "failed"
            log_line(f"FINISHED {name} -> rc={rc} ({status}) in {dt_min} min", log_fp)
            if rc == 0:
                copy_stage_figures(zoom)
            run_records.append({"stage": name, "status": status, "returncode": rc, "elapsed_min": dt_min})
            if rc != 0:
                break

        docx_rc = None
        if not paused_early:
            log_line("-" * 76, log_fp)
            log_line("GENERATING MODEL 127.2 DOCX REPORT...", log_fp)
            docx_rc = run_streamed([str(DOCX_PY), str(DOCX_BUILDER)], env, log_fp)
            log_line(f"DOCX BUILDER FINISHED -> rc={docx_rc}", log_fp)

        total_min = round((time.time() - start_all) / 60.0, 2)
        summary = {
            "completed_at": datetime.now().isoformat(),
            "paused": paused_early,
            "total_elapsed_min": total_min,
            "stages": run_records,
            "docx_returncode": docx_rc,
            "log_file": str(LOG_FILE),
        }
        SUMMARY_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        log_line(f"RUN 127.2 ENDED ({'PAUSED' if paused_early else 'COMPLETE'}) in {total_min} min. Summary -> {SUMMARY_JSON}", log_fp)

    prevent_windows_sleep(False)
    raise SystemExit(PAUSE_EXIT_CODE if paused_early else 0)


if __name__ == "__main__":
    main()
