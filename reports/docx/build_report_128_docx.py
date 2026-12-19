import os
import json
import shutil
from pathlib import Path
from datetime import datetime

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

PROJECT_ROOT = Path(__file__).resolve().parents[2]
M128_OUT = PROJECT_ROOT / "models" / "128_dual_scale_token_film" / "outputs_model128_DUAL"
REPORT_DIR = PROJECT_ROOT / "reports" / "docx"
CHARTS_DIR = REPORT_DIR / "charts_128"
DESKTOP_DIR = Path(r"C:\Users\anike\Desktop")

CLASSES_7 = ["cohesive", "noncohesive", "dispersive", "dysplasia", "normal", "no_feature", "blank"]
NAVY_HEX = "0F2744"
TEAL_HEX = "0D7A6F"
SLATE_HEX = "F1F5F9"
NAVY_RGB = RGBColor(0x0F, 0x27, 0x44)
TEAL_RGB = RGBColor(0x0D, 0x7A, 0x6F)
DARK_RGB = RGBColor(0x1E, 0x29, 0x3B)
MUTED_RGB = RGBColor(0x64, 0x74, 0x8B)


def set_cell_shading(cell, fill_hex: str):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill_hex)
    tcPr.append(shd)


def set_cell_margins(cell, top=80, bottom=80, left=120, right=120):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for m, val in [("top", top), ("bottom", bottom), ("left", left), ("right", right)]:
        node = OxmlElement(f"w:{m}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def add_heading(doc: Document, text: str, level: int = 1):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(14 if level == 1 else 10)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    run = p.add_run(text)
    run.bold = True
    if level == 1:
        run.font.size = Pt(15)
        run.font.color.rgb = NAVY_RGB
    elif level == 2:
        run.font.size = Pt(12.5)
        run.font.color.rgb = TEAL_RGB
    else:
        run.font.size = Pt(11)
        run.font.color.rgb = NAVY_RGB
    return p


def add_styled_table(doc: Document, headers: list[str], rows: list[list[str]], header_hex: str = NAVY_HEX):
    tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.style = "Table Grid"
    for j, h in enumerate(headers):
        cell = tbl.rows[0].cells[j]
        set_cell_shading(cell, header_hex)
        set_cell_margins(cell, top=80, bottom=80, left=100, right=100)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(h)
        r.bold = True
        r.font.size = Pt(9)
        r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)

    for i, row_vals in enumerate(rows):
        bg = SLATE_HEX if i % 2 == 1 else "FFFFFF"
        for j, val in enumerate(row_vals):
            cell = tbl.rows[i + 1].cells[j]
            set_cell_shading(cell, bg)
            set_cell_margins(cell, top=65, bottom=65, left=90, right=90)
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
            r = p.add_run(str(val))
            r.font.size = Pt(8.5)
            r.font.color.rgb = DARK_RGB
            if j == 0:
                r.bold = True
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def fmt_pct(v) -> str:
    return "N/A" if v is None else f"{float(v) * 100.0:.2f}%"


def build_report():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)

    mfile = M128_OUT / "model128_DUAL_metrics.json"
    metrics = json.loads(mfile.read_text(encoding="utf-8")) if mfile.exists() else None
    cm_png = M128_OUT / "confusion_matrix_model128_DUAL_test.png"

    doc = Document()
    for sec in doc.sections:
        sec.top_margin = Inches(0.75)
        sec.bottom_margin = Inches(0.75)
        sec.left_margin = Inches(0.75)
        sec.right_margin = Inches(0.75)

    tp = doc.add_paragraph()
    tp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = tp.add_run("MODEL 128: JOINT 20X↔40X CONCATENATED TOKEN-FILM + 14-PROTOTYPE OOD\nWITH CLINICAL INVASIVE STAGING PIPELINE")
    r.bold = True
    r.font.size = Pt(15)
    r.font.color.rgb = NAVY_RGB

    sp = doc.add_paragraph()
    sp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    rs = sp.add_run(
        "Team: Akshay G B, Amrutha S G, Anikethana Reddy J L, Durgesh B  |  "
        "Faculty Guides: Prof. Divya B S, Prof. Roopa\n"
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  |  Offline 80/10/10 Locked Real Evaluation"
    )
    rs.font.size = Pt(9.5)
    rs.font.color.rgb = MUTED_RGB

    add_heading(doc, "1. Architectural Pipeline Summary", level=1)
    arch_rows = [
        ["Dual-Scale Input", "20X Wide ROI (512x512) + 16 crops <-> 40X Detail ROI (512x512) + 16 crops"],
        ["Stage 1 (C <-> B)", "1 Full-ROI CNN token <-> 16 Tuned Phikon-B crop tokens -> [B, 17, 512]"],
        ["Stage 2 (Inter <-> A)", "17 Intermediate tokens <-> 16 Frozen Phikon-A tokens -> [B, 33, 512] per zoom"],
        ["Cross-Scale Fusion", "20X [B, 33, 512] <-> 40X [B, 33, 512] bidirectional cross-attn -> [B, 66, 512]"],
        ["TokenFiLM + Pooling", "Global context gamma/beta modulation across 66 tokens -> AttentionTokenPool [B, 512]"],
        ["Heads & Fusion", "Non-Normalized [B, 512] -> Classifier [B, 7] + 14 Prototypes -> 70:30 Fusion + Euclidean OOD"],
        ["WSI Clinical Staging", "S_invasive = S_C + S_NC + S_D -> P_D>=10% Stage 3 | P_NC>=10% Stage 2 | Else Stage 1"],
    ]
    add_styled_table(doc, ["Stage", "Specification"], arch_rows)

    add_heading(doc, "2. Locked Real Test Performance & OOD Calibration", level=1)
    if metrics:
        tm = metrics["test_metrics"]
        vm = metrics["val_metrics"]
        sum_rows = [[
            f"Epoch {metrics.get('best_epoch')}",
            fmt_pct(vm.get("accuracy")),
            fmt_pct(tm.get("accuracy")),
            fmt_pct(tm.get("cls_only_acc")),
            fmt_pct(tm.get("macro_f1")),
            fmt_pct(tm.get("macro_roc_auc")),
            f"{tm.get('macro_specificity', 0)*100:.2f}%",
            f"R={metrics.get('ood_threshold')} ({tm.get('ood_flagged_pct')}% OOD)",
            f"{metrics.get('peak_vram_mb')} MB",
        ]]
        add_styled_table(
            doc,
            ["Best Ep", "Val Acc", "Fused Test Acc", "Cls-Only Acc", "Macro-F1", "ROC-AUC", "Specificity", "OOD Gate", "Peak VRAM"],
            sum_rows,
        )

        # Training curve
        hist = metrics.get("history", [])
        if hist:
            fig, ax = plt.subplots(figsize=(8.6, 3.8), dpi=180)
            eps = [h["epoch"] for h in hist]
            ax.plot(eps, [h["val_acc"] * 100.0 for h in hist], marker="o", label="Fused Val Acc (%)", color="#0F2744")
            ax.plot(eps, [h["val_cls_only_acc"] * 100.0 for h in hist], marker="s", linestyle="--", label="Classifier-Only Val Acc (%)", color="#2563EB")
            ax.plot(eps, [h["val_macro_f1"] * 100.0 for h in hist], marker="^", label="Val Macro-F1 (%)", color="#0D7A6F")
            ax.set_xlabel("Epoch")
            ax.set_ylabel("Percentage (%)")
            ax.set_title("Model 128 Real Validation Convergence", fontweight="bold")
            ax.grid(True, linestyle="--", alpha=0.35)
            ax.legend(loc="lower right")
            plt.tight_layout()
            cpath = CHARTS_DIR / "model128_convergence.png"
            plt.savefig(cpath, dpi=180)
            plt.close(fig)
            doc.add_picture(str(cpath), width=Inches(6.4))
            doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER

        add_heading(doc, "3. Per-Class Locked Real Test Breakdown", level=2)
        rep = tm.get("classification_report", {})
        c_rows = []
        for cname in CLASSES_7:
            cs = rep.get(cname, {})
            c_rows.append([
                cname,
                fmt_pct(cs.get("precision")),
                fmt_pct(cs.get("recall")),
                fmt_pct(cs.get("f1-score")),
                str(int(cs.get("support", 0))),
            ])
        add_styled_table(doc, ["Class", "Precision", "Recall", "F1-Score", "Locked Test Support"], c_rows, header_hex=TEAL_HEX)

        if cm_png.exists():
            doc.add_picture(str(cm_png), width=Inches(5.0))
            doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    else:
        doc.add_paragraph("Model 128 metrics not generated yet.")

    out_docx = REPORT_DIR / "OSCC_Model_128_DualScale_TokenFiLM_Report.docx"
    doc.save(out_docx)
    print(f"[DOCX 128] Saved -> {out_docx}")
    try:
        DESKTOP_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copy2(out_docx, DESKTOP_DIR / "OSCC_Model_128_DualScale_TokenFiLM_Report.docx")
        print(f"[DOCX 128] Mirrored -> {DESKTOP_DIR / 'OSCC_Model_128_DualScale_TokenFiLM_Report.docx'}")
    except Exception as exc:
        print(f"[DOCX 128] Desktop copy warning: {exc}")


if __name__ == "__main__":
    build_report()
