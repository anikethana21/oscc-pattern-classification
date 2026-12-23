"""
frontend/app.py
---------------
Brand-new OralPath AI Clinical Histopathology Workbench (Streamlit 1.67).
Communicates with `backend/api.py` for real-time Model 127.1 (40X/20X) &
Model 128 Dual-Native inference and multi-tile WSI staging.
Spatial heatmaps are generated silently on the server in `results/heatmaps/`
and deliberately NOT displayed in this frontend UI.
"""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import requests
import streamlit as st
from PIL import Image

Image.MAX_IMAGE_PIXELS = None

FRONTEND_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = FRONTEND_DIR.parent
RESULTS_FIGURES_DIR = PROJECT_ROOT / "results" / "reports" / "figures"
API_URL = os.environ.get("ORALPATH_API_URL", "http://127.0.0.1:8787").rstrip("/")

st.set_page_config(
    page_title="OralPath AI · OSCC Clinical Workbench",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _inject_css():
    css_path = FRONTEND_DIR / "styles.css"
    css_text = css_path.read_text(encoding="utf-8") if css_path.exists() else ""
    hero_path = FRONTEND_DIR / "hero_bg.jpg"
    hero_rule = ""
    if hero_path.exists():
        b64 = base64.b64encode(hero_path.read_bytes()).decode("ascii")
        hero_rule = f".op-hero {{ background-image: url('data:image/jpeg;base64,{b64}'); background-size: cover; background-position: center right; }}"
    st.markdown(f"<style>{css_text}\n{hero_rule}</style>", unsafe_allow_html=True)


@st.cache_data(ttl=15)
def fetch_backend_health() -> dict | None:
    try:
        r = requests.get(f"{API_URL}/api/health", timeout=3)
        if r.ok:
            return r.json()
    except Exception:
        pass
    return None


@st.cache_data(ttl=30)
def fetch_models_catalog() -> dict | None:
    try:
        r = requests.get(f"{API_URL}/api/models", timeout=4)
        if r.ok:
            return r.json()
    except Exception:
        pass
    return None


def _render_prob_chart(probs_pct: dict[str, float]):
    items = sorted(probs_pct.items(), key=lambda kv: kv[1])
    labels = [k.replace("_", " ").title() for k, _ in items]
    vals = [v for _, v in items]
    colors = ["#CBD5E1" if i < len(vals) - 1 else "#0F766E" for i in range(len(vals))]

    fig, ax = plt.subplots(figsize=(6.4, 3.2), dpi=160)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    bars = ax.barh(labels, vals, color=colors, height=0.58, edgecolor="none")
    for bar, v in zip(bars, vals):
        ax.text(min(v + 1.5, 98.0), bar.get_y() + bar.get_height() / 2, f"{v:.1f}%", va="center", fontsize=8.5, fontweight="bold", color="#0F172A")
    ax.set_xlim(0, 108)
    ax.set_xlabel("Predicted Probability (%)", fontsize=9, color="#334155")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.tick_params(colors="#334155", labelsize=8.5)
    plt.tight_layout()
    st.pyplot(fig, width="stretch")
    plt.close(fig)


def main():
    _inject_css()

    health = fetch_backend_health()
    catalog = fetch_models_catalog()

    # Hero Banner
    st.markdown(
        """
        <div class="op-hero">
          <div class="op-hero-content">
            <div class="op-kicker">ORALPATH AI · CLINICAL OSCC WORKBENCH</div>
            <h1 class="op-title">Dual-Scale Histopathology Invasion &amp; Staging System</h1>
            <p class="op-subtitle">
              7-class Oral Squamous Cell Carcinoma pattern classification and Patient Invasion (POI)
              clinical staging powered by Model 127.1 (20X↔4×40X) and Model 128 Dual-Native.
            </p>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Sidebar Configuration
    with st.sidebar:
        st.subheader("System & Model Controls")
        if health:
            st.success(f"Backend Online · {health.get('gpu_name', 'CPU')}")
        else:
            st.error(f"Backend Offline ({API_URL})\nRun `LAUNCH_ORALPATH_AI.bat` or `uvicorn backend.api:app --port 8787`")

        models_list = catalog["models"] if catalog else [
            {"key": "127_1_40x", "name": "Model 127.1 · Dual-Scale (40X Primary)", "badge": "RECOMMENDED", "test_acc": "94.14%", "macro_f1": "86.45%", "roc_auc": "0.9927", "early_stop": "Stopped Ep 3 → Ep 1"},
            {"key": "127_1_20x", "name": "Model 127.1 · Dual-Scale (20X Wide-Field)", "badge": "20X", "test_acc": "92.08%", "macro_f1": "83.53%", "roc_auc": "0.9904", "early_stop": "Stopped Ep 10 → Ep 8"},
            {"key": "128_dual_native", "name": "Model 128 Dual-Native · TokenFiLM + 14 Prototypes", "badge": "DUAL-NATIVE", "test_acc": "94.76% / 91.14%", "macro_f1": "87.32% / 79.62%", "roc_auc": "0.9702", "early_stop": "Best Ep 10"},
        ]

        key_to_meta = {m["key"]: m for m in models_list}
        selected_key = st.selectbox(
            "Active Diagnostic Model",
            options=list(key_to_meta.keys()),
            format_func=lambda k: key_to_meta[k]["name"],
        )
        sel_meta = key_to_meta[selected_key]

        scale_mode = "40X"
        if selected_key == "128_dual_native":
            scale_mode = st.radio("Model 128 Input Magnification", ["40X", "20X", "DUAL"], horizontal=True)

        st.markdown("---")
        st.markdown(
            f"**Selected Model Summary**\n"
            f"- **Badge:** `{sel_meta['badge']}`\n"
            f"- **Test Accuracy:** `{sel_meta['test_acc']}`\n"
            f"- **Macro-F1:** `{sel_meta['macro_f1']}`\n"
            f"- **ROC-AUC:** `{sel_meta['roc_auc']}`\n"
            f"- **Early Stopping:** {sel_meta['early_stop']}"
        )
        st.caption("Team: Akshay G B, Amrutha S G, Anikethana Reddy J L, Durgesh B · Guides: Prof. Divya B S, Prof. Roopa")

    tab_tile, tab_wsi, tab_bench = st.tabs([
        "Single Tile Diagnosis",
        "Multi-Tile WSI Clinical Staging",
        "Model 127.1 & 128 Benchmarks",
    ])

    # ------------------------------------------------------------------
    # TAB 1: SINGLE TILE DIAGNOSIS
    # ------------------------------------------------------------------
    with tab_tile:
        col_up, col_res = st.columns([1.0, 1.35], gap="large")
        with col_up:
            st.markdown('<div class="op-card">', unsafe_allow_html=True)
            wsi_label = st.text_input("Slide / WSI Identifier", value="OSCC_Slide_Sample_01", help="Used to archive slide evaluation records on the backend.")
            tile_file = st.file_uploader("Upload Histopathology Tile (PNG / JPG / TIF)", type=["png", "jpg", "jpeg", "tif", "tiff"])
            run_tile_btn = st.button("Run Diagnostic Inference", type="primary", width="stretch", disabled=(tile_file is None or health is None))
            if tile_file is not None:
                preview_img = Image.open(tile_file).convert("RGB")
                st.image(preview_img, caption=f"Uploaded Tile: {tile_file.name} ({preview_img.size[0]}×{preview_img.size[1]})", width="stretch")
            st.markdown("</div>", unsafe_allow_html=True)

        with col_res:
            if run_tile_btn and tile_file is not None:
                with st.spinner("Running dual-scale transformer + CNN inference on GPU..."):
                    tile_file.seek(0)
                    resp = requests.post(
                        f"{API_URL}/api/predict",
                        files={"file": (tile_file.name, tile_file.getvalue(), "image/png")},
                        data={"model_key": selected_key, "wsi_name": wsi_label, "scale_mode": scale_mode},
                        timeout=120,
                    )
                if resp.ok:
                    st.session_state["last_tile_result"] = resp.json()
                else:
                    st.error(f"Inference failed: {resp.text}")

            res = st.session_state.get("last_tile_result")
            if res:
                cinfo = res["class_info"]
                risk_lvl = cinfo.get("risk_level", "neutral")
                badge_cls = f"op-risk-{risk_lvl}"
                st.markdown(
                    f"""
                    <div class="op-card">
                      <span class="op-risk-badge {badge_cls}">{cinfo['risk_tier']}</span>
                      <h2 style="margin:0 0 0.25rem 0; color:#0F172A;">{cinfo['label']}</h2>
                      <p style="margin:0; color:#475569; font-size:0.92rem;">{cinfo['note']}</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                m1, m2, m3 = st.columns(3)
                m1.metric("Predicted Pattern", res["predicted_class"].replace("_", " ").title())
                m2.metric("Confidence", f"{res['confidence']:.2f}%")
                m3.metric("Latency", f"{res['inference_ms']} ms")

                if res.get("scale_weights"):
                    sw = res["scale_weights"]
                    st.caption(f"Adaptive Dual-Scale Gate → **20X Overview:** `{sw['wide_20x']}%` | **40X Quadrants:** `{sw['quad_40x']}%`")

                if res.get("ood_info"):
                    oi = res["ood_info"]
                    ood_txt = "OUT-OF-DISTRIBUTION FLAGGED" if oi["is_outlier"] else "IN-DISTRIBUTION VERIFIED"
                    st.caption(f"Prototype OOD Check → **{ood_txt}** (`min_dist={oi['min_distance']}`, `threshold={oi['ood_threshold']}`)")

                st.markdown("**7-Class Posterior Probability Distribution**")
                _render_prob_chart(res["probabilities"])
            else:
                st.info("Upload a histopathology tile on the left and click **Run Diagnostic Inference** to view pattern probabilities and risk classification.")

    # ------------------------------------------------------------------
    # TAB 2: MULTI-TILE WSI CLINICAL STAGING
    # ------------------------------------------------------------------
    with tab_wsi:
        st.markdown('<div class="op-card">', unsafe_allow_html=True)
        wsi_case_id = st.text_input("WSI Case ID / Slide Name", value="WSI_OSCC_Case_101")
        wsi_files = st.file_uploader(
            "Upload Multiple Tiles Belonging to This WSI Slide",
            type=["png", "jpg", "jpeg", "tif", "tiff"],
            accept_multiple_files=True,
        )
        run_wsi_btn = st.button("Compute WSI Invasive Staging", type="primary", disabled=(not wsi_files or health is None))
        st.markdown("</div>", unsafe_allow_html=True)

        if run_wsi_btn and wsi_files:
            with st.spinner(f"Analyzing {len(wsi_files)} tiles for {wsi_case_id}..."):
                multipart = [("files", (f.name, f.getvalue(), "image/png")) for f in wsi_files]
                resp = requests.post(
                    f"{API_URL}/api/predict_wsi",
                    files=multipart,
                    data={"model_key": selected_key, "wsi_name": wsi_case_id, "scale_mode": scale_mode},
                    timeout=300,
                )
            if resp.ok:
                st.session_state["last_wsi_result"] = resp.json()
            else:
                st.error(f"WSI staging failed: {resp.text}")

        wsi_res = st.session_state.get("last_wsi_result")
        if wsi_res:
            stg = wsi_res["staging"]
            st.markdown(
                f"""
                <div class="op-card" style="border-left: 6px solid {stg['slide_color']};">
                  <div class="op-metric-label">AGGREGATED CLINICAL WSI STAGING ({wsi_res['wsi_name']})</div>
                  <h2 style="margin:0.2rem 0 0.2rem 0; color:#0F172A;">{stg['slide_verdict']}</h2>
                  <p style="margin:0; color:#475569; font-size:0.9rem;">
                    Evaluated <b>{wsi_res['total_tiles']}</b> tiles in <b>{wsi_res['total_ms']} ms</b> using <code>{wsi_res['model_key']}</code>.
                  </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Clinical Stage", stg["clinical_stage"])
            c2.metric("Cohesive Share (P_C)", f"{stg['P_C']}%", f"S_C = {stg['S_C']}")
            c3.metric("Non-Cohesive (P_NC)", f"{stg['P_NC']}%", f"S_NC = {stg['S_NC']}")
            c4.metric("Dispersive (P_D)", f"{stg['P_D']}%", f"S_D = {stg['S_D']}")

            tdf = pd.DataFrame([
                {"Tile File": t["filename"], "Predicted Class": t["cls"], "Confidence (%)": t["confidence"]}
                for t in wsi_res["tiles"]
            ])
            st.dataframe(tdf, width="stretch", hide_index=True)

    # ------------------------------------------------------------------
    # TAB 3: MODEL BENCHMARKS & EVALUATION FIGURES
    # ------------------------------------------------------------------
    with tab_bench:
        st.subheader("Locked Real Test Performance Summary")
        bench_rows = [
            {"Model": "Model 127.1 (40X, patience=2)", "Best / Stop Epoch": "Ep 1 / Stopped Ep 3", "Test Acc": "94.14%", "Macro-F1": "86.45%", "Weighted-F1": "94.27%", "ROC-AUC": "0.9927"},
            {"Model": "Model 127.1 (20X, patience=2)", "Best / Stop Epoch": "Ep 8 / Stopped Ep 10", "Test Acc": "92.08%", "Macro-F1": "83.53%", "Weighted-F1": "92.23%", "ROC-AUC": "0.9904"},
            {"Model": "Model 128 Dual-Native (40X Test)", "Best / Stop Epoch": "Best Ep 10 / 12 ep", "Test Acc": "94.76%", "Macro-F1": "87.32%", "Weighted-F1": "94.97%", "ROC-AUC": "0.9702"},
            {"Model": "Model 128 Dual-Native (20X Test)", "Best / Stop Epoch": "Best Ep 10 / 12 ep", "Test Acc": "91.14%", "Macro-F1": "79.62%", "Weighted-F1": "91.29%", "ROC-AUC": "0.9647"},
        ]
        st.dataframe(pd.DataFrame(bench_rows), width="stretch", hide_index=True)

        fig_pairs = [
            ("Model 127.1 [40X] Loss Curve", "loss_vs_epochs_model127_1_40X.png", "Model 127.1 [40X] Accuracy Curve", "accuracy_vs_epochs_model127_1_40X.png"),
            ("Model 127.1 [20X] Loss Curve", "loss_vs_epochs_model127_1_20X.png", "Model 127.1 [20X] Accuracy Curve", "accuracy_vs_epochs_model127_1_20X.png"),
            ("Model 127.1 [40X] Locked Test CM", "confusion_matrix_model127_1_40X_test.png", "Model 127.1 [20X] Locked Test CM", "confusion_matrix_model127_1_20X_test.png"),
        ]
        for l_cap, l_file, r_cap, r_file in fig_pairs:
            lp, rp = RESULTS_FIGURES_DIR / l_file, RESULTS_FIGURES_DIR / r_file
            if lp.exists() or rp.exists():
                col_l, col_r = st.columns(2)
                if lp.exists():
                    col_l.image(str(lp), caption=l_cap, width="stretch")
                if rp.exists():
                    col_r.image(str(rp), caption=r_cap, width="stretch")


if __name__ == "__main__":
    main()
