import os
import json
import shutil
from pathlib import Path
from datetime import datetime

os.environ.setdefault("MPLBACKEND", "Agg")

from docx import Document
from docx.shared import Inches, Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH

DOCX_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = DOCX_DIR.parents[1]
OUT_DIR = PROJECT_ROOT / "models" / "128_dual_scale_token_film" / "outputs_model128_dual_native"
DESK_REPORTS = Path(r"C:\Users\anike\Desktop\OSCC_Pattern_Classification\02_Individual_Model_Reports")

import sys
sys.path.insert(0, str(DOCX_DIR))
from build_reports_125_126_127_docx import (
    CLASSES_7,
    NAVY_RGB,
    TEAL_HEX,
    MUTED_RGB,
    add_heading_styled,
    add_styled_table,
    fmt_pct,
)


def build_native_128_docx():
    mfile = OUT_DIR / "model128_dual_native_metrics.json"
    if not mfile.exists():
        raise FileNotFoundError(f"Metrics file not found: {mfile}")
    m = json.loads(mfile.read_text(encoding="utf-8"))

    doc = Document()
    for sec in doc.sections:
        sec.top_margin = Inches(0.65)
        sec.bottom_margin = Inches(0.65)
        sec.left_margin = Inches(0.65)
        sec.right_margin = Inches(0.65)

    tp = doc.add_paragraph()
    tp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    rt = tp.add_run("MODEL 128 NATIVE DUAL-SCALE (SEPARATE 20X & 40X MANIFESTS)\nTRAINING CONVERGENCE & LOCKED TEST REPORT")
    rt.bold = True
    rt.font.size = Pt(15)
    rt.font.color.rgb = NAVY_RGB

    sp = doc.add_paragraph()
    sp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    rs = sp.add_run(
        "Team: Akshay G B, Amrutha S G, Anikethana Reddy J L, Durgesh B  |  Guides: Prof. Divya B S, Prof. Roopa\n"
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  |  Best Epoch: {m.get('best_epoch')}  |  Peak VRAM: {m.get('peak_vram_mb')} MB"
    )
    rs.font.size = Pt(9.2)
    rs.font.color.rgb = MUTED_RGB

    add_heading_styled(doc, "1. Locked Real Test Summary (40X & 20X)", level=1)
    t40 = m["test_40x_metrics"]
    t20 = m["test_20x_metrics"]
    sum_rows = []
    for tag, tm in [("40X Locked Test", t40), ("20X Locked Test", t20)]:
        sum_rows.append([
            tag,
            fmt_pct(tm["fused_accuracy"]),
            fmt_pct(tm["cls_only_acc"]),
            fmt_pct(tm["proto_only_acc"]),
            fmt_pct(tm["macro_f1"]),
            fmt_pct(tm["weighted_f1"]),
            f"R={tm['ood_threshold']} ({tm['ood_flagged_pct']}% OOD)",
        ])
    add_styled_table(
        doc,
        ["Test Split", "Fused Acc (70:30)", "Classifier-Only Acc", "Prototype-Only Acc", "Macro-F1", "Weighted-F1", "OOD Gate"],
        sum_rows,
    )

    add_heading_styled(doc, "2. Training & Validation Curves (Loss & Accuracy vs. Epochs)", level=1)
    for fname in ["loss_vs_epochs.png", "accuracy_vs_epochs.png"]:
        p = OUT_DIR / fname
        if p.exists():
            doc.add_picture(str(p), width=Inches(6.4))
            doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER

    add_heading_styled(doc, "3. Per-Class Metrics & Confusion Matrices (40X & 20X)", level=1)
    for tag, tm, cm_name in [("40X", t40, "confusion_matrix_40x.png"), ("20X", t20, "confusion_matrix_20x.png")]:
        add_heading_styled(doc, f"Model 128 Dual-Native — {tag} Locked Test Breakdown", level=2)
        rep = tm["classification_report"]
        crows = [[
            cname,
            fmt_pct(rep[cname]["f1-score"]),
            fmt_pct(rep[cname]["precision"]),
            fmt_pct(rep[cname]["recall"]),
            str(int(rep[cname]["support"])),
        ] for cname in CLASSES_7]
        add_styled_table(doc, ["Class", "F1-Score", "Precision", "Recall", "Support"], crows, header_hex=TEAL_HEX)
        cm_path = OUT_DIR / cm_name
        if cm_path.exists():
            doc.add_picture(str(cm_path), width=Inches(4.9))
            doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER

    out_docx = DOCX_DIR / "OSCC_Model_128_Dual_Native_Report.docx"
    doc.save(out_docx)
    print(f"[DOCX] Saved -> {out_docx}")
    if DESK_REPORTS.exists():
        shutil.copy2(out_docx, DESK_REPORTS / "OSCC_Model_128_Dual_Native_Report.docx")
        print(f"[DOCX] Mirrored -> {DESK_REPORTS / 'OSCC_Model_128_Dual_Native_Report.docx'}")


if __name__ == "__main__":
    build_native_128_docx()

