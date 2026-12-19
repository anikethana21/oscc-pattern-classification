import os
import sys
import shutil
from pathlib import Path
from datetime import datetime

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from docx import Document
from docx.shared import Inches, Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH

DOCX_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(DOCX_DIR))

from build_reports_125_126_127_docx import (
    CLASSES_7,
    NAVY_RGB,
    TEAL_HEX,
    MUTED_RGB,
    REPORT_DIR,
    CHARTS_DIR,
    DESKTOP_DIR,
    add_heading_styled,
    add_callout,
    add_styled_table,
    fmt_pct,
    load_all_metrics,
)


def build_single_model_report(model_id: str, subtitle: str, arch_notes: str, filename: str, loaded: dict):
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)

    doc = Document()
    for section in doc.sections:
        section.top_margin = Inches(0.75)
        section.bottom_margin = Inches(0.75)
        section.left_margin = Inches(0.75)
        section.right_margin = Inches(0.75)

    tp = doc.add_paragraph()
    tp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    tp.paragraph_format.space_after = Pt(4)
    rt = tp.add_run(f"OSCC 7-CLASS HISTOPATHOLOGY — MODEL {model_id} TECHNICAL & TEST REPORT\n{subtitle}")
    rt.bold = True
    rt.font.size = Pt(15)
    rt.font.color.rgb = NAVY_RGB

    sp = doc.add_paragraph()
    sp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    sp.paragraph_format.space_after = Pt(10)
    rs = sp.add_run(
        "Team: Akshay G B, Amrutha S G, Anikethana Reddy J L, Durgesh B  |  "
        "Faculty Guides: Prof. Divya B S, Prof. Roopa\n"
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  |  Dataset: Strict 80% Train / 10% Real Val / 10% Locked Real Test"
    )
    rs.font.size = Pt(9.5)
    rs.font.color.rgb = MUTED_RGB

    add_callout(doc, f"Model {model_id} Architecture & Experimental Mandate", arch_notes)

    add_heading_styled(doc, f"1. Model {model_id} — Locked Real Test Summary (40X & 20X)", level=1)
    summary_rows = []
    for zoom in ["40X", "20X"]:
        entry = loaded[(model_id, zoom)]
        m = entry["metrics"]
        if not m:
            summary_rows.append([zoom, "PENDING", "N/A", "N/A", "N/A", "N/A", "N/A", "N/A"])
            continue
        tm = m["test_metrics"]
        vm = m["val_metrics"]
        gates = ", ".join(f"{g:.3f}" for g in tm.get("mean_gate_weights", []))
        summary_rows.append([
            zoom,
            f"Ep {m.get('best_epoch')}",
            fmt_pct(vm.get("accuracy")),
            fmt_pct(tm.get("accuracy")),
            fmt_pct(tm.get("macro_f1")),
            fmt_pct(tm.get("weighted_f1")),
            f"{tm.get('macro_roc_auc', 0.0):.4f}",
            f"Spec {tm.get('macro_specificity', 0.0)*100:.2f}% | ECE {tm.get('ece_15', 0.0):.4f} | Gates [{gates}]",
        ])

    add_styled_table(
        doc,
        ["Zoom", "Best Ep", "Real Val Acc", "Locked Test Acc", "Macro-F1", "Weighted-F1", "ROC-AUC", "Specificity / ECE / Gates"],
        summary_rows,
    )

    # Convergence plot for 40X & 20X of this model
    m40 = loaded[(model_id, "40X")]["metrics"]
    m20 = loaded[(model_id, "20X")]["metrics"]
    if (m40 and m40.get("history")) or (m20 and m20.get("history")):
        fig, ax = plt.subplots(figsize=(8.8, 4.0), dpi=180)
        if m40 and m40.get("history"):
            eps = [h["epoch"] for h in m40["history"]]
            ax.plot(eps, [h["val_acc"] * 100.0 for h in m40["history"]], marker="o", lw=2.0, color="#0F2744", label=f"M{model_id} 40X ValAcc")
            ax.plot(eps, [h["val_macro_f1"] * 100.0 for h in m40["history"]], marker="x", lw=1.4, linestyle="--", color="#2563EB", label=f"M{model_id} 40X Macro-F1")
        if m20 and m20.get("history"):
            eps = [h["epoch"] for h in m20["history"]]
            ax.plot(eps, [h["val_acc"] * 100.0 for h in m20["history"]], marker="s", lw=2.0, color="#0D7A6F", label=f"M{model_id} 20X ValAcc")
            ax.plot(eps, [h["val_macro_f1"] * 100.0 for h in m20["history"]], marker="^", lw=1.4, linestyle="--", color="#10B981", label=f"M{model_id} 20X Macro-F1")
        ax.set_title(f"Model {model_id} — Real Validation Convergence Across Epochs", fontweight="bold")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Percentage (%)")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(loc="lower right", fontsize=8.5)
        plt.tight_layout()
        p_conv = CHARTS_DIR / f"model{model_id}_convergence.png"
        plt.savefig(p_conv, dpi=180)
        plt.close(fig)
        doc.add_picture(str(p_conv), width=Inches(6.4))
        doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER

    add_heading_styled(doc, f"2. Model {model_id} — Per-Class Metrics & Confusion Matrices", level=1)
    for zoom in ["40X", "20X"]:
        entry = loaded[(model_id, zoom)]
        m = entry["metrics"]
        add_heading_styled(doc, f"Model {model_id} [{zoom}] Locked Real Test Breakdown", level=2)
        if not m:
            doc.add_paragraph("Pending metrics.")
            continue
        tm = m["test_metrics"]
        ds = m["dataset_splits"]
        p = doc.add_paragraph()
        p.add_run(
            f"Best Epoch: {m.get('best_epoch')} | Peak VRAM: {m.get('peak_vram_mb')} MB | "
            f"Splits (Train / Real Val / Locked Test): {ds['train_pool']} / {ds['val_real']} / {ds['test_real']} | "
            f"Macro-PR-AUC: {fmt_pct(tm.get('macro_pr_auc'))} | Mean Gates: {tm.get('mean_gate_weights')}"
        ).font.size = Pt(9)

        rep = tm.get("classification_report", {})
        crows = []
        for cname in CLASSES_7:
            cs = rep.get(cname, {})
            crows.append([
                cname,
                fmt_pct(cs.get("precision")),
                fmt_pct(cs.get("recall")),
                fmt_pct(cs.get("f1-score")),
                str(int(cs.get("support", 0))),
            ])
        add_styled_table(doc, ["Class", "Precision", "Recall", "F1-Score", "Locked Test Support"], crows, header_hex=TEAL_HEX)

        if entry["cm_png"]:
            doc.add_picture(str(entry["cm_png"]), width=Inches(5.0))
            doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER

    out_docx = REPORT_DIR / filename
    doc.save(out_docx)
    print(f"[DOCX] Saved -> {out_docx}")
    try:
        DESKTOP_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copy2(out_docx, DESKTOP_DIR / filename)
        print(f"[DOCX] Mirrored -> {DESKTOP_DIR / filename}")
    except Exception as exc:
        print(f"[DOCX] Desktop copy warning: {exc}")


def main():
    loaded = load_all_metrics()
    build_single_model_report(
        model_id="125",
        subtitle="Tri-Branch (Phikon-A Frozen + Phikon-B Tuned + TileCNN) + Bidirectional Cross-Attention + Softmax Gate (No Hypersphere)",
        arch_notes=(
            "Model 125 adapts the Model 104.4 Tri-Branch backbone with Bidirectional Cross-Attention across all three branches "
            "(Branch C <-> Branch B, then Intermediate <-> Branch A) and Dynamic Softmax Gating, intentionally dropping the 512-D "
            "Hypersphere, Prototypes, and ArcFace head in favor of a direct MLP classifier (512 -> 256 -> 128 -> 7) + FocalLoss (gamma=2.0). "
            "Trained using traditional D4 dihedral augmentation and balanced EPOCH_TARGETS; evaluated on 100% real untouched Val & Locked Test tiles."
        ),
        filename="OSCC_Model_125_TriBranch_CrossAttn_Report.docx",
        loaded=loaded,
    )
    build_single_model_report(
        model_id="127",
        subtitle="Parallel Dual-Scale Optical Coupling (1x 20X Overview <-> 4x 40X Quadrants) + Scale Gate (No Hypersphere)",
        arch_notes=(
            "Model 127 honors the 1-to-4 optical magnification area ratio on 1024x1024 fields: a single 20X overview stream (512x512 -> "
            "16 tokens) engages in 2-stage Bidirectional Cross-Attention with 4 native 512x512 40X quadrants (16 aligned quadrant tokens), "
            "modulated by a dynamic Scale Gate [w_20x, w_40x] without Hypersphere/ArcFace. Model 127 [40X] achieved the highest overall "
            "Locked Test accuracy (96.28%) and Macro-F1 (90.55%) across the entire 125-128 suite."
        ),
        filename="OSCC_Model_127_DualScale_20x40x_Report.docx",
        loaded=loaded,
    )


if __name__ == "__main__":
    main()
