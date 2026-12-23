"""
extract_e_dataset.py
--------------------
Foolproof extraction and deduplication of OSCC 20X and 40X zip archives from Downloads
(plus existing E:\\20x and E:\\40x folders) into a unified 7-class directory structure:

    E:\\OSCC_Dataset\\
      ├── 20X\\
      │     ├── cohesive\\
      │     ├── dysplasia\\
      │     ├── noncohesive\\
      │     ├── dispersive\\
      │     ├── normal\\
      │     ├── no_feature\\
      │     └── blank\\
      ├── 40X\\
      │     ├── cohesive\\
      │     ├── dysplasia\\
      │     ├── noncohesive\\
      │     ├── dispersive\\
      │     ├── normal\\
      │     ├── no_feature\\
      │     └── blank\\
      └── extraction_manifest.csv

Foolproof Guarantees:
  1. Exact deterministic routing for all zip internal folders and zip names.
  2. Strict image extension + header validation (skips junk/corrupt/0-byte files).
  3. Per-(zoom, class) MD5 byte-level deduplication (never keeps identical copies).
  4. Unique source-tagged filenames (never silently overwrites different images with same name).
"""

import os
import re
import hashlib
import zipfile
from pathlib import Path
from collections import Counter
import pandas as pd

CLASSES_7 = [
    "cohesive",
    "dysplasia",
    "noncohesive",
    "dispersive",
    "normal",
    "no_feature",
    "blank",
]

IMG_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}

DOWNLOADS_DIR = Path(r"C:\Users\anike\Downloads")
DEST_ROOT = Path(r"E:\OSCC_Dataset")

ZIP_PREFIXES = (
    "durgesh-20261208",
    "akshay-20261208",
    "anotated",
    "ed ",
    "ed(",
)


def classify_zip_entry(zip_name: str, entry_path: str) -> tuple[str | None, str | None]:
    """Determines exact (zoom, class_name) for a zip member."""
    z_low = zip_name.lower()
    p_norm = entry_path.replace("\\", "/").lower()
    parts = [pt.strip() for pt in p_norm.split("/") if pt.strip()]
    folder_str = "/".join(parts[:-1])

    # Determine zoom ("20X" or "40X")
    if "20x" in folder_str or "20x" in z_low:
        zoom = "20X"
    elif "40x" in folder_str or "40x" in z_low:
        zoom = "40X"
    else:
        zoom = None

    # Determine class from inner folder hierarchy first, then fallback to zip filename
    cls = None
    for part in reversed(parts[:-1]):
        clean = part.replace("-", "_").strip()
        if "noncohesive" in clean or "non_cohesive" in clean:
            cls = "noncohesive"
            break
        if "cohesive" in clean and "non" not in clean:
            cls = "cohesive"
            break
        if "dispersive" in clean or "dispersed" in clean:
            cls = "dispersive"
            break
        if "no_feature" in clean or "no feature" in clean or "nofeature" in clean:
            cls = "no_feature"
            break
        if "blank" in clean:
            cls = "blank"
            break
        if clean == "ed" or "dysplasia" in clean or re.search(r"(?:^|[.\s_-])ed$", clean):
            cls = "dysplasia"
            break
        if "normal" in clean and "anotation" not in clean and "annotated" not in clean and "47" not in clean and "56" not in clean:
            cls = "normal"
            break

    # Special case: anotated_normal40x_47-55 & 56-64 only have folder "anotated_normal40x_..."
    if cls is None and "normal" in z_low:
        cls = "normal"

    return zoom, cls


def is_valid_image_bytes(data: bytes, ext: str) -> bool:
    if len(data) < 64:
        return False
    if ext == ".png":
        return data[:8] == b"\x89PNG\r\n\x1a\n"
    if ext in {".jpg", ".jpeg"}:
        return data[:2] == b"\xff\xd8"
    if ext in {".tif", ".tiff"}:
        return data[:4] in (b"II*\x00", b"MM\x00*")
    if ext == ".bmp":
        return data[:2] == b"BM"
    return True


def make_source_tag(zip_name: str, entry_path: str) -> str:
    z_low = zip_name.lower()
    if z_low.startswith("durgesh"):
        return "durgesh"
    if z_low.startswith("akshay"):
        return "akshay"
    if "ed" in z_low:
        return "ed_team"
    if "normal" in z_low or "anotated" in z_low:
        return "normal_team"
    return "ext"


def main():
    DEST_ROOT.mkdir(parents=True, exist_ok=True)
    for zoom in ("20X", "40X"):
        for cls in CLASSES_7:
            (DEST_ROOT / zoom / cls).mkdir(parents=True, exist_ok=True)

    seen_md5 = {(z, c): set() for z in ("20X", "40X") for c in CLASSES_7}
    used_names = {(z, c): set() for z in ("20X", "40X") for c in CLASSES_7}
    manifest_rows = []
    stats = Counter()

    zips = sorted([z for z in DOWNLOADS_DIR.glob("*.zip") if z.name.startswith(ZIP_PREFIXES)])
    print(f"[Extractor] Found {len(zips)} target OSCC archives in {DOWNLOADS_DIR}")

    for idx, zpath in enumerate(zips, start=1):
        print(f"[{idx}/{len(zips)}] Extracting {zpath.name} ({zpath.stat().st_size/(1024**2):.1f} MB)...", flush=True)
        try:
            with zipfile.ZipFile(zpath, "r") as zf:
                members = [m for m in zf.infolist() if not m.is_dir() and "__MACOSX" not in m.filename]
                for info in members:
                    ext = Path(info.filename).suffix.lower()
                    if ext not in IMG_EXTS:
                        stats["skipped_non_image"] += 1
                        continue

                    zoom, cls = classify_zip_entry(zpath.name, info.filename)
                    if zoom not in ("20X", "40X") or cls not in CLASSES_7:
                        stats["skipped_unmapped"] += 1
                        print(f"  [UNMAPPED] {zpath.name} -> {info.filename}", flush=True)
                        continue

                    data = zf.read(info.filename)
                    if not is_valid_image_bytes(data, ext):
                        stats["skipped_corrupt"] += 1
                        print(f"  [CORRUPT] {zpath.name} -> {info.filename}", flush=True)
                        continue

                    md5_hex = hashlib.md5(data).hexdigest()
                    key = (zoom, cls)
                    if md5_hex in seen_md5[key]:
                        stats["skipped_duplicate_md5"] += 1
                        continue
                    seen_md5[key].add(md5_hex)

                    tag = make_source_tag(zpath.name, info.filename)
                    orig_stem = Path(info.filename).stem
                    candidate_name = f"{tag}__{orig_stem}{ext}"
                    counter = 1
                    while candidate_name.lower() in used_names[key]:
                        candidate_name = f"{tag}__{orig_stem}__{counter}{ext}"
                        counter += 1
                    used_names[key].add(candidate_name.lower())

                    dest_path = DEST_ROOT / zoom / cls / candidate_name
                    dest_path.write_bytes(data)

                    stats[f"saved_{zoom}_{cls}"] += 1
                    stats["total_saved"] += 1
                    manifest_rows.append({
                        "file_path": str(dest_path),
                        "zoom": zoom,
                        "class_name": cls,
                        "source": zpath.name,
                        "original_path": info.filename,
                        "md5": md5_hex,
                        "bytes": len(data),
                    })
        except Exception as e:
            print(f"  [ERROR] Failed reading {zpath.name}: {e}", flush=True)
            stats["zip_errors"] += 1

    # Also merge existing curated E:\20x and E:\40x tiles (keeping originals intact, MD5 deduped)
    existing_sources = [
        ("20X", Path(r"E:\20x")),
        ("40X", Path(r"E:\40x")),
    ]
    for zoom, src_root in existing_sources:
        if not src_root.exists():
            continue
        print(f"[Extractor] Merging existing curated folder {src_root} into {DEST_ROOT / zoom}...", flush=True)
        for p in sorted(src_root.rglob("*")):
            if not p.is_file():
                continue
            ext = p.suffix.lower()
            if ext not in IMG_EXTS:
                continue
            _, cls = classify_zip_entry("", str(p))
            if cls not in CLASSES_7:
                continue
            data = p.read_bytes()
            if not is_valid_image_bytes(data, ext):
                stats["skipped_corrupt"] += 1
                continue
            md5_hex = hashlib.md5(data).hexdigest()
            key = (zoom, cls)
            if md5_hex in seen_md5[key]:
                stats["skipped_duplicate_md5"] += 1
                continue
            seen_md5[key].add(md5_hex)

            candidate_name = f"curated__{p.stem}{ext}"
            counter = 1
            while candidate_name.lower() in used_names[key]:
                candidate_name = f"curated__{p.stem}__{counter}{ext}"
                counter += 1
            used_names[key].add(candidate_name.lower())

            dest_path = DEST_ROOT / zoom / cls / candidate_name
            dest_path.write_bytes(data)

            stats[f"saved_{zoom}_{cls}"] += 1
            stats["total_saved"] += 1
            manifest_rows.append({
                "file_path": str(dest_path),
                "zoom": zoom,
                "class_name": cls,
                "source": str(src_root),
                "original_path": str(p),
                "md5": md5_hex,
                "bytes": len(data),
            })

    manifest_df = pd.DataFrame(manifest_rows)
    manifest_df.to_csv(DEST_ROOT / "extraction_manifest.csv", index=False)

    print("\n" + "=" * 72)
    print("  EXTRACTION COMPLETE — SUMMARY")
    print("=" * 72)
    print(f"Total Valid Unique Tiles Saved : {stats['total_saved']}")
    print(f"Exact MD5 Duplicates Skipped   : {stats['skipped_duplicate_md5']}")
    print(f"Non-Image Files Skipped        : {stats['skipped_non_image']}")
    print(f"Corrupt Images Skipped         : {stats['skipped_corrupt']}")
    print(f"Unmapped Entries Skipped       : {stats['skipped_unmapped']}")
    print(f"Zip Errors                     : {stats['zip_errors']}")
    if not manifest_df.empty:
        print("\nPer-Zoom & Per-Class Unique Counts:")
        print(pd.crosstab(manifest_df["class_name"], manifest_df["zoom"], margins=True))


if __name__ == "__main__":
    main()
