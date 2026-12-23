import os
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
TRAINER = PROJECT_ROOT / "models" / "128_dual_scale_token_film" / "train_model128_dual_native.py"
DOCX_BUILDER = PROJECT_ROOT / "reports" / "docx" / "build_report_128_dual_native_docx.py"
LOG_FILE = PROJECT_ROOT / "overnight_128_dual_native.log"
SUMMARY_JSON = PROJECT_ROOT / "overnight_128_dual_native_summary.json"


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


def log_line(msg: str, fp):
    line = f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    fp.write(line + "\n")
    fp.flush()


def run_streamed(cmd: list[str], env: dict, fp) -> int:
    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, bufsize=1, env=env, cwd=str(PROJECT_ROOT),
    )
    assert proc.stdout is not None
    for raw in proc.stdout:
        line = raw.rstrip("\r\n")
        print(line, flush=True)
        fp.write(line + "\n")
        fp.flush()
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

    t0 = time.time()
    with open(LOG_FILE, "a", encoding="utf-8") as fp:
        log_line("=" * 74, fp)
        log_line("STARTING MODEL 128 NATIVE DUAL-SCALE (OFFLINE | SEPARATE 20X & 40X)", fp)
        log_line("=" * 74, fp)
        rc_train = run_streamed(
            [
                str(VENV_PY),
                str(TRAINER),
                "--manifest_20x", r"E:\OSCC_Dataset\manifest_20X_122_3split.csv",
                "--manifest_40x", r"E:\OSCC_Dataset\manifest_40X_122_3split.csv",
                "--batch_size", "2",
                "--grad_accum", "4",
                "--epochs", "12",
                "--patience", "5",
                "--workers", "3",
                "--prefetch_factor", "2",
            ],
            env,
            fp,
        )
        elapsed_min = round((time.time() - t0) / 60.0, 2)
        log_line(f"Model 128 Dual-Native training finished -> rc={rc_train} in {elapsed_min} min", fp)

        rc_docx = 1
        if rc_train == 0:
            log_line("Building OSCC_Model_128_Dual_Native_Report.docx...", fp)
            rc_docx = run_streamed([str(DOCX_PY), str(DOCX_BUILDER)], env, fp)
            log_line(f"DOCX builder finished -> rc={rc_docx}", fp)

        with open(SUMMARY_JSON, "w", encoding="utf-8") as sf:
            json.dump({
                "completed_at": datetime.now().isoformat(),
                "train_returncode": rc_train,
                "docx_returncode": rc_docx,
                "elapsed_min": elapsed_min,
            }, sf, indent=2)

    prevent_windows_sleep(False)


if __name__ == "__main__":
    main()

