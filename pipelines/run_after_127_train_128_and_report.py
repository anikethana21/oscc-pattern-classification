"""
Offline Wait-and-Chain Orchestrator for Model 128 + Comparative Report.
Uses 0 MB GPU VRAM while waiting quietly for overnight_125_126_127_summary.json
to confirm Models 125, 126, 127 have released the RTX 4070, then trains Model 128
end-to-end offline and generates its DOCX report.
"""
import os
import sys
import json
import time
import ctypes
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

WAIT_FOR_SUMMARY = PROJECT_ROOT / "overnight_125_126_127_summary.json"
TRAINER_128 = PROJECT_ROOT / "models" / "128_dual_scale_token_film" / "train_model128.py"
DOCX_BUILDER_128 = PROJECT_ROOT / "reports" / "docx" / "build_report_128_docx.py"
LOG_FILE = PROJECT_ROOT / "overnight_128.log"
SUMMARY_128 = PROJECT_ROOT / "overnight_128_summary.json"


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


def gpu_compute_busy() -> bool:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
            text=True,
            timeout=10,
        )
        pids = [x.strip() for x in out.splitlines() if x.strip()]
        return len(pids) > 0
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
    prevent_windows_sleep(True)
    env = os.environ.copy()
    env.update({
        "KMP_DUPLICATE_LIB_OK": "TRUE",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "MPLBACKEND": "Agg",
        "PYTHONUNBUFFERED": "1",
    })

    with open(LOG_FILE, "a", encoding="utf-8") as log_fp:
        log_line("=" * 74, log_fp)
        log_line("MODEL 128 OFFLINE AUTO-CHAIN WATCHER STARTED (0 MB VRAM standby)", log_fp)
        log_line(f"Waiting for {WAIT_FOR_SUMMARY} and GPU idle...", log_fp)

        while True:
            if WAIT_FOR_SUMMARY.exists() and not gpu_compute_busy():
                # Double-check after 10s to guarantee clean teardown
                time.sleep(10)
                if not gpu_compute_busy():
                    break
            time.sleep(60)

        log_line("Models 125-127 completed and GPU is free! Launching Model 128 training...", log_fp)
        t0 = time.time()
        rc_train = run_streamed(
            [
                str(VENV_PY),
                str(TRAINER_128),
                "--batch_size", "2",
                "--grad_accum", "4",
                "--epochs", "12",
                "--patience", "5",
                "--workers", "4",
            ],
            env,
            log_fp,
        )
        train_min = round((time.time() - t0) / 60.0, 2)
        log_line(f"Model 128 training finished -> rc={rc_train} in {train_min} min", log_fp)

        log_line("Generating Model 128 DOCX report...", log_fp)
        rc_docx = run_streamed([str(DOCX_PY), str(DOCX_BUILDER_128)], env, log_fp)
        log_line(f"Model 128 DOCX finished -> rc={rc_docx}", log_fp)

        with open(SUMMARY_128, "w", encoding="utf-8") as sf:
            json.dump({
                "completed_at": datetime.now().isoformat(),
                "train_returncode": rc_train,
                "docx_returncode": rc_docx,
                "elapsed_min": train_min,
            }, sf, indent=2)

    prevent_windows_sleep(False)


if __name__ == "__main__":
    main()
