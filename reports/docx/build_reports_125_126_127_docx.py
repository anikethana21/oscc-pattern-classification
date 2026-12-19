import os
import json
import shutil
from pathlib import Path
from datetime import datetime

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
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
SUITE_DIR = PROJECT_ROOT / "models" / "125_127_tri_branch_no_sphere"
REPORT_DIR = PROJECT_ROOT / "reports" / "docx"
CHARTS_DIR = REPORT_DIR / "charts_125_127"
DESKTOP_DIR = Path(r"C:\Users\anike\Desktop")

CLASSES_7 = ["cohesive", "noncohesive", "dispersive", "dysplasia", "normal", "no_feature", "blank"]

NAVY_HEX = "0F2744"
TEAL_HEX = "0D7A6F"
SLATE_HEX = "F1F5F9"
CRIMSON_HEX = "991B1B"

NAVY_RGB = RGBColor(0x0F, 0x27, 0x44)
TEAL_RGB = RGBColor(0x0D, 0x7A, 0x6F)
DARK_RGB = RGBColor(0x1E, 0x29, 0x3B)
MUTED_RGB = RGBColor(0x64, 0x74, 0x8B)

STAGES = [
    ("125", "40X", "Model 125 (Baseline Tri-Branch + X-Attn, D4)"),
    ("125", "20X", "Model 125 (Baseline Tri-Branch + X-Attn, D4)"),
    ("126", "40X", "Model 126 (Balanced 1:1 + Heavy Aug + Latent SMOTE)"),
    ("126", "20X", "Model 126 (Balanced 1:1 + Heavy Aug + Latent SMOTE)"),
    ("127", "40X", "Model 127 (Dual-Scale 20X <-> 4x40X Cross-Attn)"),
    ("127", "20X", "Model 127 (Dual-Scale 20X <-> 4x40X Cross-Attn)"),
]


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


def add_heading_styled(doc: Document, text: str, level: int = 1):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(14 if level == 1 else 10)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    run = p.add_run(text)
    run.bold = True
    if level == 1:
        run.font.size = Pt(15)
        run.font.color.rgb = NAVY_RGB
        pBdr = OxmlElement("w:pBdr")
        bottom = OxmlElement("w:bottom")
        bottom.set(qn("w:val"), "single")
        bottom.set(qn("w:sz"), "8")
        bottom.set(qn("w:space"), "4")
        bottom.set(qn("w:color"), TEAL_HEX)
        pBdr.append(bottom)
        p._p.get_or_add_pPr().append(pBdr)
    elif level == 2:
        run.font.size = Pt(12.5)
        run.font.color.rgb = TEAL_RGB
    else:
        run.font.size = Pt(11)
        run.font.color.rgb = NAVY_RGB
    return p


def add_callout(doc: Document, title: str, body: str, fill_hex: str = "EFF6FF"):
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = tbl.cell(0, 0)
    set_cell_shading(cell, fill_hex)
    set_cell_margins(cell, top=120, bottom=120, left=160, right=160)
    p = cell.paragraphs[0]
    p.paragraph_format.space_after = Pt(2)
    r_title = p.add_run(title + "\n")
    r_title.bold = True
    r_title.font.size = Pt(10.5)
    r_title.font.color.rgb = NAVY_RGB
    r_body = p.add_run(body)
    r_body.font.size = Pt(9.5)
    r_body.font.color.rgb = DARK_RGB
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def add_styled_table(doc: Document, headers: list[str], rows: list[list[str]], header_hex: str = NAVY_HEX):
    tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.style = "Table Grid"

    hdr_cells = tbl.rows[0].cells
    for j, h in enumerate(headers):
        set_cell_shading(hdr_cells[j], header_hex)
        set_cell_margins(hdr_cells[j], top=80, bottom=80, left=100, right=100)
        p = hdr_cells[j].paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(h)
        r.bold = True
        r.font.size = Pt(9)
        r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)

    for i, row_vals in enumerate(rows):
        row_cells = tbl.rows[i + 1].cells
        bg = SLATE_HEX if i % 2 == 1 else "FFFFFF"
        for j, val in enumerate(row_vals):
            set_cell_shading(row_cells[j], bg)
            set_cell_margins(row_cells[j], top=65, bottom=65, left=90, right=90)
            p = row_cells[j].paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
            r = p.add_run(str(val))
            r.font.size = Pt(8.5)
            r.font.color.rgb = DARK_RGB
            if j == 0:
                r.bold = True

    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return tbl


def load_all_metrics() -> dict:
    loaded = {}
    for mid, zoom, title in STAGES:
        out_dir = SUITE_DIR / f"outputs_model{mid}_{zoom}"
        mfile = out_dir / f"model{mid}_{zoom}_metrics.json"
        cm_png = out_dir / f"confusion_matrix_model{mid}_{zoom}_test.png"
        entry = {
            "model_id": mid,
            "zoom": zoom,
            "title": title,
            "out_dir": out_dir,
            "metrics": None,
            "cm_png": cm_png if cm_png.exists() else None,
        }
        if mfile.exists():
            try:
                with open(mfile, "r", encoding="utf-8") as f:
                    entry["metrics"] = json.load(f)
            except Exception:
                entry["metrics"] = None
        loaded[(mid, zoom)] = entry
    return loaded


def generate_comparative_charts(loaded: dict):
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    chart_paths = {}

    # 1. Locked Test Accuracy & Macro-F1 Comparison Bar Chart
    labels = []
    accs = []
    f1s = []
    specs = []
    for mid, zoom, _ in STAGES:
        m = loaded[(mid, zoom)]["metrics"]
        if m and not m.get("dry_run", False):
            labels.append(f"M{mid}\n({zoom})")
            tm = m["test_metrics"]
            accs.append(tm["accuracy"] * 100.0)
            f1s.append(tm["macro_f1"] * 100.0)
            specs.append(tm["macro_specificity"] * 100.0)

    if labels:
        x = np.arange(len(labels))
        w = 0.26
        fig, ax = plt.subplots(figsize=(9.5, 4.6), dpi=180)
        b1 = ax.bar(x - w, accs, w, label="Locked Test Accuracy (%)", color="#0F2744")
        b2 = ax.bar(x, f1s, w, label="Macro-F1 (%)", color="#0D7A6F")
        b3 = ax.bar(x + w, specs, w, label="Macro-Specificity (%)", color="#2563EB")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=9, fontweight="bold")
        ax.set_ylim(0, 108)
        ax.set_ylabel("Score (%)", fontsize=10, fontweight="bold")
        ax.set_title("Models 125, 126 & 127 — Locked 10% Real Test Comparison", fontsize=12, fontweight="bold")
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.legend(loc="lower right", fontsize=8.5)
        for bars in (b1, b2, b3):
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}", ha="center", va="bottom", fontsize=7.5)
        plt.tight_layout()
        p_bar = CHARTS_DIR / "comparative_test_metrics.png"
        plt.savefig(p_bar, dpi=180)
        plt.close(fig)
        chart_paths["comparative_bar"] = p_bar

    # 2. Validation Convergence Curves
    has_hist = any(
        loaded[k]["metrics"] and not loaded[k]["metrics"].get("dry_run", False) and len(loaded[k]["metrics"].get("history", [])) > 1
        for k in loaded
    )
    if has_hist:
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=180)
        colors = {"125": "#0F2744", "126": "#0D7A6F", "127": "#DC2626"}
        for ax, zoom in zip(axes, ["40X", "20X"]):
            for mid in ["125", "126", "127"]:
                m = loaded[(mid, zoom)]["metrics"]
                if m and not m.get("dry_run", False) and m.get("history"):
                    eps = [h["epoch"] for h in m["history"]]
                    vac = [h["val_acc"] * 100.0 for h in m["history"]]
                    vf1 = [h["val_macro_f1"] * 100.0 for h in m["history"]]
                    ax.plot(eps, vac, marker="o", lw=2.0, color=colors[mid], label=f"M{mid} ValAcc")
                    ax.plot(eps, vf1, marker="x", lw=1.4, linestyle="--", color=colors[mid], alpha=0.75, label=f"M{mid} MacroF1")
            ax.set_title(f"{zoom} Real Validation Convergence", fontsize=11, fontweight="bold")
            ax.set_xlabel("Epoch", fontsize=9)
            ax.set_ylabel("Percentage (%)", fontsize=9)
            ax.grid(True, linestyle="--", alpha=0.35)
            ax.legend(fontsize=7.5, loc="lower right")
        plt.tight_layout()
        p_conv = CHARTS_DIR / "validation_convergence.png"
        plt.savefig(p_conv, dpi=180)
        plt.close(fig)
        chart_paths["convergence"] = p_conv

    return chart_paths


def fmt_pct(val) -> str:
    if val is None:
        return "N/A"
    return f"{float(val) * 100.0:.2f}%"


def build_docx():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    loaded = load_all_metrics()
    charts = generate_comparative_charts(loaded)

    doc = Document()
    for section in doc.sections:
        section.top_margin = Inches(0.75)
        section.bottom_margin = Inches(0.75)
        section.left_margin = Inches(0.75)
        section.right_margin = Inches(0.75)

    # Cover Header Banner
    title_p = doc.add_paragraph()
    title_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title_p.paragraph_format.space_after = Pt(4)
    r_t = title_p.add_run("OSCC 7-CLASS HISTOPATHOLOGY ABLATION SUITE\nMODELS 125, 126 & 127 — TECHNICAL & EXPERIMENTAL REPORT")
    r_t.bold = True
    r_t.font.size = Pt(16)
    r_t.font.color.rgb = NAVY_RGB

    sub_p = doc.add_paragraph()
    sub_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    sub_p.paragraph_format.space_after = Pt(10)
    r_s = sub_p.add_run(
        "Team: Akshay G B, Amrutha S G, Anikethana Reddy J L, Durgesh B  |  "
        "Faculty Guides: Prof. Divya B S, Prof. Roopa\n"
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  |  "
        "Dataset: Strict 80% Train / 10% Real Val / 10% Locked Real Test"
    )
    r_s.font.size = Pt(9.5)
    r_s.font.color.rgb = MUTED_RGB

    add_callout(
        doc,
        "Core Architectural Mandate (No Hypersphere / Locked Real Evaluation)",
        "All three models drop the 512-D Hypersphere, Prototype Cosine Bank, and ArcFace heads used in 111/112/122, "
        "reverting to the Model 104.4 MLP Classifier Head (512 -> 256 -> 128 -> 7) trained with Multi-Class Focal Loss "
        "(gamma=2.0). Cross-Attention and Dynamic Softmax Gating are retained and cleanly ablated across data-balancing "
        "(Model 126) and Dual-Scale 20X <-> 40X 1-to-4 optical coupling (Model 127). Validation and Locked Test splits "
        "remain 100% untouched real PNG tiles with zero augmentation and zero synthetic oversampling.",
    )

    # Section 1: Side-by-Side Matrix
    add_heading_styled(doc, "1. Comparative Design Matrix: Models 125, 126 & 127", level=1)
    design_rows = [
        [
            "Model 125\n(Cross-Attn Baseline)",
            "Model 104.4 Tri-Branch\n(Phikon-A Frozen + Phikon-B Tuned + TileCNN)",
            "Bidirectional X-Attn across Branch A/B/C + 3-Branch Softmax Gate",
            "Traditional balanced epoch targets + D4 + mild blur/jitter",
            "Disabled",
            "MLP 512->256->128->7 + FocalLoss(gamma=2.0)",
        ],
        [
            "Model 126\n(1:1 Balanced + Heavy Aug + SMOTE)",
            "Identical to Model 125\n(Tri-Branch + Bidirectional X-Attn + Gate)",
            "Bidirectional X-Attn across Branch A/B/C + 3-Branch Softmax Gate",
            "1:1 equal pool (1200/cls @40X = 8400; 1000/cls @20X = 7000) + Heavy Aug",
            "Latent SMOTE (512-D Beta(2,2) convex mix, Train only)",
            "MLP 512->256->128->7 + FocalLoss(gamma=2.0)",
        ],
        [
            "Model 127\n(Dual-Scale 20X <-> 40X)",
            "Parallel Dual-Scale Spine\n(20X Wide Phikon-A+CNN <-> 40X 4-Quad Phikon-B+CNN)",
            "2-Stage Inter-Scale X-Attn (20X Overview <-> 4x 40X Quadrants) + Scale Gate",
            "Traditional balanced epoch targets + synced 1024x1024 D4 transform",
            "Disabled",
            "MLP 512->256->128->7 + FocalLoss(gamma=2.0)",
        ],
    ]
    add_styled_table(
        doc,
        ["Model", "Backbone Spine", "Attention & Gating", "Train Sampling & Aug", "SMOTE", "Head & Loss"],
        design_rows,
    )

    # Section 2: Tiling, Resolution Flow & Optical Geometry
    add_heading_styled(doc, "2. WSI Tiling Geometry, Token Dimensions & Gating Mechanism", level=1)
    p_geo = doc.add_paragraph()
    p_geo.paragraph_format.space_after = Pt(6)
    p_geo.add_run(
        "Raw extracted pathology PNG tiles on disk (E:\\OSCC_Dataset) are predominantly 2048x2048 px patches. "
        "In Models 125 and 126, each image is ingested at 512x512 and fanned into: "
        "(1) a 4x4 grid of 16 sub-crops upsampled to 224x224 -> [B, 16, 768] frozen Phikon-A tokens (Branch A) "
        "and fine-tuned Phikon-B tokens (Branch B), plus (2) full 512x512 -> TileCNN -> AdaptiveAvgPool2d(4x4) -> "
        "[B, 16, 256] spatial morphology tokens (Branch C). All three token streams are linearly projected into "
        "[B, 16, 512], fused via two BidirectionalCrossAttentionBlock stages (C<->B then Mid<->A), pooled via "
        "AttentionTokenPool, and modulated by DynamicGatingNetwork ([B, 3] softmax weights [w_a, w_b, w_c]).\n\n"
        "In Model 127, each sample is processed at 1024x1024 to honor the optical magnification factor (2x linear = 4x area): "
        "one 20X overview downsampled to 512x512 produces 16 wide-field tokens [B, 16, 512], while the 1024x1024 native "
        "canvas is partitioned into 4 contiguous 512x512 high-resolution 40X quadrants (Top-Left, Top-Right, Bottom-Left, "
        "Bottom-Right; 2x2 sub-crops per quadrant -> 16 aligned tokens). Dual BidirectionalCrossAttentionBlocks exchange "
        "context directly between wide 20X architecture and 40X cellular quadrants before Scale Gating ([w_20x, w_40x])."
    ).font.size = Pt(9.5)

    # Section 3: Locked Test Quantitative Summary
    add_heading_styled(doc, "3. Quantitative Results (Val & 10% Locked Real Test)", level=1)
    summary_rows = []
    for mid, zoom, _ in STAGES:
        entry = loaded[(mid, zoom)]
        m = entry["metrics"]
        if not m:
            summary_rows.append([f"Model {mid}", zoom, "PENDING", "PENDING", "PENDING", "PENDING", "PENDING", "PENDING", "N/A"])
            continue
        status_prefix = "[DRY-RUN] " if m.get("dry_run", False) else ""
        tm = m["test_metrics"]
        vm = m["val_metrics"]
        gates = ", ".join(f"{g:.2f}" for g in tm.get("mean_gate_weights", []))
        summary_rows.append([
            f"{status_prefix}Model {mid}",
            zoom,
            f"Ep {m.get('best_epoch', '-')}",
            fmt_pct(vm.get("accuracy")),
            fmt_pct(tm.get("accuracy")),
            fmt_pct(tm.get("macro_f1")),
            fmt_pct(tm.get("weighted_f1")),
            fmt_pct(tm.get("macro_roc_auc")),
            f"{tm.get('macro_specificity', 0.0)*100:.2f}% / ECE {tm.get('ece_15', 0.0):.4f} / [{gates}]",
        ])

    add_styled_table(
        doc,
        ["Model", "Zoom", "Best Ep", "Val Acc", "Locked Test Acc", "Test Macro-F1", "Weighted-F1", "ROC-AUC", "Spec / ECE / Gates"],
        summary_rows,
    )

    if "comparative_bar" in charts:
        doc.add_picture(str(charts["comparative_bar"]), width=Inches(6.6))
        doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER

    if "convergence" in charts:
        doc.add_picture(str(charts["convergence"]), width=Inches(6.6))
        doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER

    # Section 4: Per-Model Per-Class Locked Test Details & Confusion Matrices
    add_heading_styled(doc, "4. Per-Model Locked Test Class Breakdown & Confusion Matrices", level=1)
    for mid, zoom, title in STAGES:
        entry = loaded[(mid, zoom)]
        m = entry["metrics"]
        add_heading_styled(doc, f"Model {mid} [{zoom}] — {title}", level=2)
        if not m:
            p = doc.add_paragraph(f"Status: No metrics file generated yet at {entry['out_dir']}.")
            p.runs[0].font.size = Pt(9.5)
            continue

        tm = m["test_metrics"]
        ds = m["dataset_splits"]
        meta_p = doc.add_paragraph()
        meta_p.add_run(
            f"Mode: {'DRY-RUN VERIFICATION' if m.get('dry_run') else 'FULL TRAINING RUN'} | "
            f"Best Epoch: {m.get('best_epoch')} | Peak VRAM: {m.get('peak_vram_mb')} MB | "
            f"Splits (Train Pool / Real Val / Locked Test): {ds['train_pool']} / {ds['val_real']} / {ds['test_real']}\n"
            f"Locked Test Acc: {fmt_pct(tm['accuracy'])} | Macro-F1: {fmt_pct(tm['macro_f1'])} | "
            f"Macro-PR-AUC: {fmt_pct(tm.get('macro_pr_auc'))} | Mean Gate Weights: {tm.get('mean_gate_weights')}"
        ).font.size = Pt(9)

        rep = tm.get("classification_report", {})
        cls_rows = []
        for cname in CLASSES_7:
            cstats = rep.get(cname, {})
            cls_rows.append([
                cname,
                fmt_pct(cstats.get("precision")),
                fmt_pct(cstats.get("recall")),
                fmt_pct(cstats.get("f1-score")),
                str(int(cstats.get("support", 0))),
            ])
        add_styled_table(doc, ["Class", "Precision", "Recall", "F1-Score", "Real Test Support"], cls_rows, header_hex=TEAL_HEX)

        if entry["cm_png"]:
            doc.add_picture(str(entry["cm_png"]), width=Inches(4.9))
            doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER

    out_docx = REPORT_DIR / "OSCC_Models_125_126_127_Comparative_Report.docx"
    doc.save(out_docx)
    print(f"[DOCX] Saved report -> {out_docx}")

    try:
        DESKTOP_DIR.mkdir(parents=True, exist_ok=True)
        desk_copy = DESKTOP_DIR / "OSCC_Models_125_126_127_Comparative_Report.docx"
        shutil.copy2(out_docx, desk_copy)
        print(f"[DOCX] Mirrored report -> {desk_copy}")
    except Exception as exc:
        print(f"[DOCX] Desktop copy warning: {exc}")


if __name__ == "__main__":
    build_docx()
