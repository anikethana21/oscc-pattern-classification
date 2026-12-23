"""
export_model.py
---------------
Exports deployment checkpoint bundles for Model 127.1 and Model 128 Dual-Native
into `weights/` without altering training outputs.
"""

import argparse
import shutil
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
WEIGHTS_DIR = PROJECT_ROOT / "weights"

EXPORT_SOURCES = {
    "127_1_40x": PROJECT_ROOT / "models" / "127.1_dual_scale_val_loss" / "outputs_model127_1_40X" / "weights" / "model127_1_40X_best.pt",
    "127_1_20x": PROJECT_ROOT / "models" / "127.1_dual_scale_val_loss" / "outputs_model127_1_20X" / "weights" / "model127_1_20X_best.pt",
    "128_dual_native": PROJECT_ROOT / "models" / "128_dual_scale_token_film" / "outputs_model128_dual_native" / "weights" / "model128_dual_native_best.pt",
}


def export_checkpoint(model_key: str) -> Path:
    src = EXPORT_SOURCES[model_key]
    if not src.exists():
        raise FileNotFoundError(f"Source checkpoint missing: {src}")
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    dst = WEIGHTS_DIR / src.name
    shutil.copy2(src, dst)
    return dst


def main():
    parser = argparse.ArgumentParser(description="Export OralPath AI trained checkpoints to weights/")
    parser.add_argument("--model", type=str, default="all", choices=["all", *EXPORT_SOURCES.keys()])
    args = parser.parse_args()
    keys = list(EXPORT_SOURCES.keys()) if args.model == "all" else [args.model]
    for k in keys:
        dst = export_checkpoint(k)
        print(f"[EXPORTED] {k} -> {dst}")


if __name__ == "__main__":
    main()
