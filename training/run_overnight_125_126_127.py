import os
import sys
import json
import time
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
SUITE_DIR = PROJECT_ROOT / "models" / "125_127_tri_branch_no_sphere"
TRAINERS = {
    "125": SUITE_DIR / "train_model125.py",
    "126": SUITE_DIR / "train_model126.py",
    "127": SUITE_DIR / "train_model127.py",
}
DOCX_BUILDER = PROJECT_ROOT / "reports" / "docx" / "build_reports_125_126_127_docx.py"
LOG_FILE = PROJECT_ROOT / "overnight_125_126_127.log"
SUMMARY_JSON = PROJECT_ROOT / "overnight_125_126_127_summary.json"

STAGES = [
    {"name": "Model_125_40X", "model_id": "125", "zoom": "40X", "bs": 6, "accum": 1, "epochs": 12, "patience": 5},
    {"name": "Model_125_20X", "model_id": "125", "zoom": "20X", "bs": 6, "accum": 1, "epochs": 12, "patience": 5},
    {"name": "Model_126_40X", "model_id": "126", "zoom": "40X", "bs": 6, "accum": 1, "epochs": 12, "patience": 5},
    {"name": "Model_126_20X", "model_id": "126", "zoom": "20X", "bs": 6, "accum": 1, "epochs": 12, "patience": 5},
    {"name": "Model_127_40X", "model_id": "127", "zoom": "40X", "bs": 4, "accum": 2, "epochs": 12, "patience": 5},
    {"name": "Model_127_20X", "model_id": "127", "zoom": "20X", "bs": 4, "accum": 2, "epochs": 12, "patience": 5},
]


def prevent_windows_sleep(enable: bool = True):
    try:
        ES_CONTINUOUS = 0x80000000
        ES_SYSTEM_REQUIRED = 0x00000001
        ES_DISPLAY_REQUIRED = 0x00000002
        if enable:
            ctypes.windll.kernel32.SetThreadExecutionState(
                ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED
            )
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


def stage_is_complete(stage: dict) -> bool:
    out_dir = SUITE_DIR / f"outputs_model{stage['model_id']}_{stage['zoom']}"
    mfile = out_dir / f"model{stage['model_id']}_{stage['zoom']}_metrics.json"
    ckpt = out_dir / "weights" / f"model{stage['model_id']}_{stage['zoom']}_best.pt"
    if not (mfile.exists() and ckpt.exists()):
        return False
    try:
        with open(mfile, "r", encoding="utf-8") as f:
            data = json.load(f)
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


def main():
    parser = argparse.ArgumentParser(description="Offline Overnight Orchestrator for OSCC Models 125, 126, 127")
    parser.add_argument("--skip_done", action="store_true", help="Skip stages with completed non-dry-run metrics & weights")
    parser.add_argument("--epochs", type=int, default=0, help="Override max epochs for all stages (0 = use per-stage default 12)")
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
        log_line("STARTING OFFLINE OVERNIGHT SUITE: OSCC MODELS 125, 126, 127 (40X & 20X)", log_fp)
        log_line(f"Python GPU Env: {VENV_PY} | Skip Done: {args.skip_done}", log_fp)
        log_line("=" * 76, log_fp)

        for st in STAGES:
            name = st["name"]
            if args.skip_done and stage_is_complete(st):
                log_line(f"[SKIP] {name} already has completed real training weights & metrics.", log_fp)
                run_records.append({"stage": name, "status": "skipped", "returncode": 0, "elapsed_min": 0.0})
                continue

            ep = args.epochs if args.epochs > 0 else st["epochs"]
            log_line("-" * 76, log_fp)
            log_line(
                f"LAUNCHING {name} (model={st['model_id']}, zoom={st['zoom']}, "
                f"bs={st['bs']}, accum={st['accum']}, epochs={ep}, patience={st['patience']})",
                log_fp,
            )
            t0 = time.time()
            cmd = [
                str(VENV_PY),
                str(TRAINERS[st["model_id"]]),
                "--save_tag", st["zoom"],
                "--batch_size", str(st["bs"]),
                "--grad_accum", str(st["accum"]),
                "--epochs", str(ep),
                "--patience", str(st["patience"]),
                "--workers", "4",
            ]
            rc = run_streamed(cmd, env, log_fp)
            dt_min = round((time.time() - t0) / 60.0, 2)
            status = "done" if rc == 0 else "failed"
            log_line(f"FINISHED {name} -> rc={rc} ({status}) in {dt_min} min", log_fp)
            run_records.append({"stage": name, "status": status, "returncode": rc, "elapsed_min": dt_min})

        # Build comprehensive comparative DOCX report (gracefully handles any partial failures)
        log_line("-" * 76, log_fp)
        log_line("GENERATING COMPARATIVE DOCX REPORT (125 vs 126 vs 127)...", log_fp)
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
        with open(SUMMARY_JSON, "w", encoding="utf-8") as sf:
            json.dump(summary, sf, indent=2)

        log_line(f"OVERNIGHT SUITE COMPLETE in {total_min} min. Summary -> {SUMMARY_JSON}", log_fp)

    prevent_windows_sleep(False)


if __name__ == "__main__":
    main()
