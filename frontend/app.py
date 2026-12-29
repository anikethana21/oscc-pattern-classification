"""
app.py — Minimal Frontend for OralPath AI (Frosted Glassmorphism UI)
====================================================================
- Top navbar: OralPath AI (left) | HOME, ABOUT, CONTACT (right)
  * About & Contact open in a new tab/window (target="_blank")
- Before analysis: Frosted-glass upload card centered on screen
- After analysis : 50/50 split layout:
    * Left  : Upload card + ANALYZE IMAGE → button
    * Right : Low-opacity WSI heatmap overlay + 5-class Analysis Results box

Powered offline by Model 127.2 (20X Wide-Field).
"""

import base64
import os
import sys
import tempfile
from pathlib import Path
from typing import Dict, Tuple

import streamlit as st
from PIL import Image

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

_TMP_DIR = Path(r"D:\Project\_tmp")
_TMP_DIR.mkdir(parents=True, exist_ok=True)
os.environ["TMP"] = str(_TMP_DIR)
os.environ["TEMP"] = str(_TMP_DIR)
os.environ["TMPDIR"] = str(_TMP_DIR)
tempfile.tempdir = str(_TMP_DIR)

# ------------------------------------------------------------------------------
# 1. PAGE CONFIG & REPO PATH
# ------------------------------------------------------------------------------
st.set_page_config(
    page_title="OralPath AI",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="collapsed",
)

BASE_DIR = Path(__file__).resolve().parent
REPO_ROOT = BASE_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

CSS_PATH = BASE_DIR / "styles.css"
BG_PATH = BASE_DIR / "hero1_bg.png"
MODEL_KEY = "127_2_20x"
WEIGHTS_PATH = REPO_ROOT / "models" / "127.2_dual_scale_p3" / "outputs_model127_2_20X" / "weights" / "model127_2_20X_best.pt"


# ------------------------------------------------------------------------------
# 2. CACHED MODEL WARMUP (Prevents reloading weights across Streamlit reruns)
# ------------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def _ensure_model_loaded(model_key: str, ckpt_path_str: str):
    from inference.predict import get_loaded_model
    get_loaded_model(model_key, override_checkpoint=ckpt_path_str)
    return True


# ------------------------------------------------------------------------------
# 3. LOAD CUSTOM CSS + BACKGROUND IMAGE
# ------------------------------------------------------------------------------
def load_css_and_bg(css_path: Path, bg_path: Path) -> None:
    css = css_path.read_text(encoding="utf-8") if css_path.exists() else ""
    if bg_path.exists():
        ext = bg_path.suffix.lower().lstrip(".")
        mime = "png" if ext == "png" else "jpeg"
        b64_bg = base64.b64encode(bg_path.read_bytes()).decode("utf-8")
        bg_css = f"""
        .stApp {{
            background-image: url("data:image/{mime};base64,{b64_bg}");
            background-size: cover;
            background-position: center;
            background-attachment: fixed;
            background-repeat: no-repeat;
        }}
        """
    else:
        bg_css = """
        .stApp {
            background: linear-gradient(135deg, #f0f9ff 0%, #e0f2fe 100%);
        }
        """

    st.markdown(f"<style>{css}\n{bg_css}</style>", unsafe_allow_html=True)


load_css_and_bg(CSS_PATH, BG_PATH)

# ------------------------------------------------------------------------------
# 4. TOP NAVBAR (HOME | ABOUT | CONTACT — opens About/Contact in a new tab)
# ------------------------------------------------------------------------------
st.markdown(
    """
    <div class="op-navbar">
        <div class="op-brand">OralPath AI</div>
        <div class="op-nav-links">
            <a href="/" target="_self">HOME</a>
            <a href="/About" target="_blank" rel="noopener noreferrer">ABOUT</a>
            <a href="/Contact" target="_blank" rel="noopener noreferrer">CONTACT</a>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ------------------------------------------------------------------------------
# 5. 5-CLASS DISPLAY METADATA (High-contrast colors for light frosted card)
# ------------------------------------------------------------------------------
STAGE_STYLE: Dict[str, Dict[str, str]] = {
    "Normal": {
        "subtitle": "Benign Squamous Epithelium",
        "color": "#15803d",
    },
    "Pre-cancer": {
        "subtitle": "Epithelial Dysplasia Detected",
        "color": "#b45309",
    },
    "Stage 1": {
        "subtitle": "Cohesive Invasive OSCC",
        "color": "#ea580c",
    },
    "Stage 2": {
        "subtitle": "Non-Cohesive Invasive OSCC",
        "color": "#dc2626",
    },
    "Stage 3": {
        "subtitle": "High-Risk Dispersed Invasive OSCC",
        "color": "#b91c1c",
    },
}

# ------------------------------------------------------------------------------
# 6. BACKEND INTEGRATION (WSI-LEVEL PIPELINE — MODEL 127.2 20X)
# ------------------------------------------------------------------------------
def analyze_wsi_with_backend(uploaded_file, progress_bar=None) -> Tuple[Image.Image, str]:
    """
    Runs fast batched WSI-level inference on an uploaded slide/tile image using Model 127.2 (20X).
    """
    if progress_bar is not None:
        progress_bar.progress(0.05, text="Preparing OralPath AI engine...")
    _ensure_model_loaded(MODEL_KEY, str(WEIGHTS_PATH))

    tmp_path = None
    try:
        suffix = Path(uploaded_file.name).suffix or ".tiff"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix, dir=str(_TMP_DIR)) as tmp:
            tmp.write(uploaded_file.getbuffer())
            tmp_path = tmp.name

        from inference.wsi_pipeline import run_wsi_pipeline

        def _cb(frac: float, msg: str):
            if progress_bar is not None:
                progress_bar.progress(frac, text=msg)

        overlay_img, stage, _ = run_wsi_pipeline(
            wsi_path=tmp_path,
            weights_path=str(WEIGHTS_PATH),
            tile_size=1024,
            wsi_opacity=0.35,
            model_key=MODEL_KEY,
            wsi_display_name=uploaded_file.name,
            progress_cb=_cb,
        )
        if stage == "Precancerous":
            stage = "Pre-cancer"
        if overlay_img is None:
            raise RuntimeError("Heatmap overlay could not be generated.")
        return overlay_img.convert("RGB"), stage
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


# ------------------------------------------------------------------------------
# 7. SESSION STATE & SAFE PRE-LAYOUT SYNC
# ------------------------------------------------------------------------------
if "analysis_done" not in st.session_state:
    st.session_state.analysis_done = False
if "heatmap_overlay" not in st.session_state:
    st.session_state.heatmap_overlay = None
if "predicted_stage" not in st.session_state:
    st.session_state.predicted_stage = None
if "last_filename" not in st.session_state:
    st.session_state.last_filename = None

_cur_upload = st.session_state.get("wsi_uploader")
if st.session_state.analysis_done:
    if (
        _cur_upload is None
        or st.session_state.heatmap_overlay is None
        or _cur_upload.name != st.session_state.last_filename
    ):
        st.session_state.analysis_done = False
        st.session_state.heatmap_overlay = None
        st.session_state.predicted_stage = None


def render_upload_card(show_inline_result: bool = False):
    """Renders the frosted-glass upload dialog card."""
    st.markdown(
        """
        <div class="op-card-header">
            <h1 class="op-card-title">OralPath AI</h1>
            <p class="op-card-sub">Upload a whole-slide image (.TIFF / .PNG) for instant OSCC analysis</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    uploaded_wsi = st.file_uploader(
        "Drop your image here",
        type=["tiff", "tif", "png", "jpg", "jpeg"],
        help="Supported: TIFF (.tiff, .tif) and Microscopy Tiles (.png, .jpg)",
        key="wsi_uploader",
    )

    analyze_clicked = st.button(
        "ANALYZE IMAGE  →",
        type="primary",
        width="stretch",
        disabled=(uploaded_wsi is None),
    )

    if analyze_clicked and uploaded_wsi is not None:
        prog = st.progress(0.0, text="Starting analysis...")
        try:
            overlay, stage = analyze_wsi_with_backend(uploaded_wsi, progress_bar=prog)
            prog.empty()
            st.session_state.heatmap_overlay = overlay
            st.session_state.predicted_stage = stage
            st.session_state.last_filename = uploaded_wsi.name
            st.session_state.analysis_done = True
            st.rerun()
        except Exception as exc:
            prog.empty()
            st.session_state.analysis_done = False
            st.session_state.heatmap_overlay = None
            st.error(f"Analysis failed: {exc}")

    if show_inline_result:
        st.markdown(
            """
            <div class="op-results-box">
                <div class="op-results-title">Analysis Results</div>
                <div class="op-results-placeholder">Upload a WSI / microscopy image to view stage prediction</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ------------------------------------------------------------------------------
# 8. DYNAMIC LAYOUT
#    - Before analysis: Upload card centered on screen
#    - After analysis : Equal 50/50 split (Upload on Left | Heatmap + Verdict on Right)
# ------------------------------------------------------------------------------
if not (st.session_state.analysis_done and st.session_state.heatmap_overlay is not None):
    _, center_col, _ = st.columns([1.1, 1.8, 1.1])
    with center_col:
        st.markdown('<div class="op-center-spacer"></div>', unsafe_allow_html=True)
        with st.container(border=True):
            render_upload_card(show_inline_result=True)
else:
    left_col, right_col = st.columns(2, gap="large")

    with left_col:
        with st.container(border=True):
            render_upload_card(show_inline_result=False)

    with right_col:
        stage = st.session_state.predicted_stage
        style = STAGE_STYLE.get(stage, STAGE_STYLE["Normal"])

        with st.container(border=True):
            st.image(st.session_state.heatmap_overlay, width="stretch")
            st.markdown(
                f"""
                <div class="op-results-box">
                    <div class="op-results-title">Analysis Results</div>
                    <div class="op-results-verdict" style="color: {style['color']};">
                        {stage} — {style['subtitle']}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
