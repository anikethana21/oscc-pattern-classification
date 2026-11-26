"""
curator_app.py (Directory IQ)
-----------------------------
Interactive Probability-Sorted Tile Curation App for OSCC Active Learning.

Allows rapid review of mined WSI tiles:
  - Filters by WSI folder, Magnification (20x / 40x), and Predicted Class
    (defaulting to `dispersive` at the top, sorted by descending probability).
  - Displays each tile with its probability score, coordinates, and WSI name.
  - One-click Keep (confirms predicted class), Re-label / Move (e.g., move to
    noncohesive, cohesive, dysplasia, normal), or Discard.
  - Tracks curated tile counts per class for retraining Model 110.
"""

import os
import shutil
from pathlib import Path
import pandas as pd
import streamlit as st
from PIL import Image

PROJECT_ROOT = Path("D:/Project")
DEFAULT_MINING_DIR = PROJECT_ROOT / "wsi_mining_output"
DEFAULT_CURATED_DIR = PROJECT_ROOT / "curated_unique_tiles"

PRIORITY_CLASSES = [
    "dispersive",
    "noncohesive",
    "cohesive",
    "dysplasia",
    "normal",
    "no_feature",
]

st.set_page_config(
    page_title="Directory IQ · OSCC Tile Curator",
    page_icon="🗂️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("🗂️ Directory IQ — WSI Tile Curation & Active Learning Studio")
st.caption("Review highest-probability Dispersive & Non-Cohesive candidates first, then Keep, Re-label, or Discard.")

# -----------------------------------------------------------------------------
# Sidebar Configuration & Directory Setup
# -----------------------------------------------------------------------------
st.sidebar.header("📁 Directories")
mining_dir_str = st.sidebar.text_input("Mined WSI Output Directory", value=str(DEFAULT_MINING_DIR))
curated_dir_str = st.sidebar.text_input("Curated Output Directory", value=str(DEFAULT_CURATED_DIR))

mining_dir = Path(mining_dir_str)
curated_dir = Path(curated_dir_str)
discard_dir = curated_dir / "_discarded"

manifest_path = mining_dir / "mining_manifest_sorted.csv"

if not mining_dir.exists() or not manifest_path.exists():
    st.warning(
        f"Mining manifest not found at `{manifest_path}`.\n\n"
        "Run `pipelines/wsi_auto_mine.py --wsi_dir <YOUR_WSI_FOLDER>` first to generate "
        "probability-sorted 20x & 40x tiles."
    )
    st.stop()

df = pd.read_csv(manifest_path)
# Keep only tiles that still exist in the mining folder (unprocessed)
df = df[df["tile_path"].apply(lambda p: Path(p).exists())].copy()

st.sidebar.markdown("---")
st.sidebar.header("🔍 Queue Filters")

wsi_options = ["All WSIs"] + sorted(df["wsi_name"].unique().tolist())
selected_wsi = st.sidebar.selectbox("Filter by WSI Slide", wsi_options)

zoom_options = ["All Zooms", "20x", "40x"]
selected_zoom = st.sidebar.selectbox("Magnification", zoom_options)

avail_classes = [c for c in PRIORITY_CLASSES if c in df["pred_class"].unique()]
selected_class = st.sidebar.selectbox(
    "Predicted Class (Dispersive First)",
    avail_classes if avail_classes else sorted(df["pred_class"].unique().tolist()),
)

min_conf = st.sidebar.slider("Minimum Probability Threshold", 0.0, 1.0, 0.50, 0.05)
tiles_per_page = st.sidebar.select_slider("Tiles per View", options=[4, 8, 12, 16, 24], value=8)

# Curated Stats in Sidebar
st.sidebar.markdown("---")
st.sidebar.header("📊 Curated Unique Tiles")
for cls in PRIORITY_CLASSES[:4]:
    cnt_20 = len(list((curated_dir / "20x" / cls).glob("*.png"))) if (curated_dir / "20x" / cls).exists() else 0
    cnt_40 = len(list((curated_dir / "40x" / cls).glob("*.png"))) if (curated_dir / "40x" / cls).exists() else 0
    st.sidebar.write(f"**{cls.capitalize()}**: `{cnt_20}` (20x) · `{cnt_40}` (40x)")

# Apply filters & sort descending by probability
filtered = df[df["pred_class"] == selected_class].copy()
if selected_wsi != "All WSIs":
    filtered = filtered[filtered["wsi_name"] == selected_wsi]
if selected_zoom != "All Zooms":
    filtered = filtered[filtered["zoom"] == selected_zoom]
filtered = filtered[filtered["confidence"] >= min_conf]
filtered.sort_values(by="confidence", ascending=False, inplace=True)

st.markdown(
    f"Showing **{min(len(filtered), tiles_per_page)}** of **{len(filtered)}** remaining "
    f"`{selected_class}` candidates (sorted by highest probability first)."
)

if filtered.empty:
    st.success("All matching tiles in this queue have been curated!")
    st.stop()


def move_tile(src_path: str, zoom: str, target_class: str, discard: bool = False):
    src = Path(src_path)
    if not src.exists():
        return
    if discard:
        dest_dir = discard_dir / zoom
    else:
        dest_dir = curated_dir / zoom / target_class
    dest_dir.mkdir(parents=True, exist_ok=True)
    shutil.move(str(src), str(dest_dir / f"{src.parent.parent.parent.name}__{src.name}"))


# Display tile grid (4 columns)
batch = filtered.head(tiles_per_page).reset_index(drop=True)
cols = st.columns(4)

for idx, row in batch.iterrows():
    col = cols[idx % 4]
    with col:
        tile_path = row["tile_path"]
        img = Image.open(tile_path)
        st.image(img, use_container_width=True)
        st.markdown(
            f"**Prob:** `{row['confidence'] * 100:.2f}%` | **{row['zoom']}**  \n"
            f"`{row['wsi_name']}` (x={row['x']}, y={row['y']})"
        )

        # Quick action buttons
        b1, b2 = st.columns(2)
        with b1:
            if st.button(f"✅ Keep ({selected_class})", key=f"keep_{tile_path}", use_container_width=True):
                move_tile(tile_path, row["zoom"], selected_class)
                st.rerun()
        with b2:
            if st.button("🗑️ Discard", key=f"disc_{tile_path}", use_container_width=True):
                move_tile(tile_path, row["zoom"], selected_class, discard=True)
                st.rerun()

        # Re-label / Move dropdown
        other_classes = [c for c in PRIORITY_CLASSES if c != selected_class]
        move_target = st.selectbox(
            "Move to:",
            ["-- Re-label --"] + other_classes,
            key=f"move_sel_{tile_path}",
            label_visibility="collapsed",
        )
        if move_target != "-- Re-label --":
            move_tile(tile_path, row["zoom"], move_target)
            st.rerun()
