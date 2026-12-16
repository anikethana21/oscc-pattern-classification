r"""
prepare_3way_manifests.py
-------------------------
Builds leak-free 80% Train / 10% Val / 10% Locked Test stratified manifests
for Model 122 (MAPS-Flagship 3-Split) from E:\OSCC_Dataset\manifest_{40X,20X}.csv.

Guarantees:
  - Preserves 100% of the existing `train` partition (80%).
  - Splits ONLY the existing `val` partition (20%) deterministically 50/50
    (stratified by class_name, seed=42) into `val` (10%) and `test` (10%).
  - Zero overlap across train / val / test.
r"""

from pathlib import Path
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit


def create_3split(src_csv: Path, dst_csv: Path, seed: int = 42) -> pd.DataFrame:
    df = pd.read_csv(src_csv).copy()
    if "split" not in df.columns:
        raise ValueError(f"Missing 'split' column in {src_csv}")

    val_mask = df["split"] == "val"
    val_sub = df.loc[val_mask].copy()
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.5, random_state=seed)
    v_rel_idx, t_rel_idx = next(splitter.split(val_sub, val_sub["label"]))

    val_indices = val_sub.index[v_rel_idx]
    test_indices = val_sub.index[t_rel_idx]
    df.loc[val_indices, "split"] = "val"
    df.loc[test_indices, "split"] = "test"

    # Integrity verification
    tr_paths = set(df.loc[df["split"] == "train", "file_path"])
    va_paths = set(df.loc[df["split"] == "val", "file_path"])
    te_paths = set(df.loc[df["split"] == "test", "file_path"])
    assert len(tr_paths & va_paths) == 0, "Leakage train <-> val"
    assert len(tr_paths & te_paths) == 0, "Leakage train <-> test"
    assert len(va_paths & te_paths) == 0, "Leakage val <-> test"

    df.to_csv(dst_csv, index=False)
    return df


def main():
    pairs = [
        (Path(r"E:\OSCC_Dataset\manifest_40X.csv"), Path(r"E:\OSCC_Dataset\manifest_40X_122_3split.csv"), "40X"),
        (Path(r"E:\OSCC_Dataset\manifest_20X.csv"), Path(r"E:\OSCC_Dataset\manifest_20X_122_3split.csv"), "20X"),
    ]
    for src, dst, tag in pairs:
        if not src.exists():
            raise FileNotFoundError(f"Source manifest missing: {src}")
        df = create_3split(src, dst)
        print(f"=== {tag} -> {dst} (Total {len(df)}) ===")
        ct = pd.crosstab(df["class_name"], df["split"])[["train", "val", "test"]]
        print(ct)
        print("Split Totals:", df["split"].value_counts().to_dict(), "\n")


if __name__ == "__main__":
    main()
