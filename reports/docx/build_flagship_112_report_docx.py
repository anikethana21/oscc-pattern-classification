r"""
build_flagship_112_report_docx.py
--------------------------------
Generates the comprehensive publication-grade Microsoft Word (.docx) technical
report covering Models 110, 111, and 112 (MAPS-Flagship), the 27,251-tile
multi-collector OSCC benchmark (40X & 20X), automated WSI curation pipelines,
and the Frosted-Glass clinical web application.

Student Investigators : Akshay G B, Amrutha S G, Anikethana Reddy J L, Durgesh B
Faculty Guides        : Prof. Divya B S, Prof. Roopa
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn

PROJECT_ROOT = Path(r"D:\Project")
FIG_DIR = PROJECT_ROOT / "reports" / "figures"
DOCX_DIR = PROJECT_ROOT / "reports" / "docx"
FIG_DIR.mkdir(parents=True, exist_ok=True)
DOCX_DIR.mkdir(parents=True, exist_ok=True)

OUT_REPO_DOCX = DOCX_DIR / "OSCC_MAPS_Flagship_110_111_112_Comprehensive_Report.docx"
OUT_DESKTOP_DOCX = Path(r"C:\Users\anike\Desktop\OSCC_MAPS_Flagship_110_111_112_Comprehensive_Report.docx")

# Palette constants
NAVY_HEX = "0F2544"
TEAL_HEX = "0D6E7A"
CRIMSON_HEX = "9B1C3D"
SLATE_BG = "F3F6FA"
HIGHLIGHT_BG = "E6F4F8"
BORDER_HEX = "CBD5E1"


# -----------------------------------------------------------------------------
# XML Styling Helpers
# -----------------------------------------------------------------------------
def set_cell_bg(cell, fill_hex: str):
    tcPr = cell._tc.get_or_add_tcPr()
    tcPr.append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>'))


def set_cell_margins(cell, top=90, bottom=90, left=130, right=130):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for side, val in [("top", top), ("bottom", bottom), ("left", left), ("right", right)]:
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def style_table_borders(table, border_hex=BORDER_HEX):
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="6" w:space="0" w:color="{border_hex}"/>'
        f'<w:bottom w:val="single" w:sz="8" w:space="0" w:color="{NAVY_HEX}"/>'
        f'<w:insideH w:val="single" w:sz="4" w:space="0" w:color="{border_hex}"/>'
        f'<w:left w:val="none"/><w:right w:val="none"/><w:insideV w:val="none"/>'
        f"</w:tblBorders>"
    )
    tblPr.append(borders)


def add_callout_box(doc, title: str, body: str, accent_hex: str = TEAL_HEX, bg_hex: str = "F0F9FF"):
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = tbl.rows[0].cells[0]
    set_cell_bg(cell, bg_hex)
    set_cell_margins(cell, top=120, bottom=120, left=180, right=160)
    tcPr = cell._tc.get_or_add_tcPr()
    tcPr.append(
        parse_xml(
            f'<w:tcBorders {nsdecls("w")}>'
            f'<w:left w:val="single" w:sz="24" w:space="0" w:color="{accent_hex}"/>'
            f'<w:top w:val="none"/><w:right w:val="none"/><w:bottom w:val="none"/>'
            f"</w:tcBorders>"
        )
    )
    p = cell.paragraphs[0]
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(2)
    r_t = p.add_run(title + "\n")
    r_t.bold = True
    r_t.font.size = Pt(10.5)
    r_t.font.color.rgb = RGBColor.from_string(accent_hex)
    r_b = p.add_run(body)
    r_b.font.size = Pt(9.5)
    r_b.font.color.rgb = RGBColor(0x1E, 0x29, 0x3B)
    sp = doc.add_paragraph()
    sp.paragraph_format.space_before = Pt(0)
    sp.paragraph_format.space_after = Pt(4)


def add_heading(doc, text: str, level: int = 1):
    h = doc.add_heading(text, level=level)
    run = h.runs[0]
    if level == 1:
        run.font.size = Pt(16)
        run.font.bold = True
        run.font.color.rgb = RGBColor(0x0F, 0x25, 0x44)
        h.paragraph_format.space_before = Pt(14)
        h.paragraph_format.space_after = Pt(6)
        pPr = h._p.get_or_add_pPr()
        pPr.append(
            parse_xml(
                f'<w:pBdr {nsdecls("w")}><w:bottom w:val="single" w:sz="8" w:space="3" w:color="{TEAL_HEX}"/></w:pBdr>'
            )
        )
    elif level == 2:
        run.font.size = Pt(12.5)
        run.font.bold = True
        run.font.color.rgb = RGBColor(0x0D, 0x6E, 0x7A)
        h.paragraph_format.space_before = Pt(10)
        h.paragraph_format.space_after = Pt(4)
    else:
        run.font.size = Pt(10.5)
        run.font.bold = True
        run.font.color.rgb = RGBColor(0x33, 0x41, 0x55)
        h.paragraph_format.space_before = Pt(7)
        h.paragraph_format.space_after = Pt(2)
    return h


def add_styled_table(doc, headers: list[str], rows: list[list[str]], header_hex: str = NAVY_HEX, highlight_last: bool = False, highlight_rows: set[int] | None = None):
    tbl = doc.add_table(rows=1, cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    style_table_borders(tbl)

    for idx, htxt in enumerate(headers):
        c = tbl.rows[0].cells[idx]
        c.text = htxt
        c.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        set_cell_bg(c, header_hex)
        set_cell_margins(c, top=100, bottom=100, left=110, right=110)
        r = c.paragraphs[0].runs[0]
        r.font.bold = True
        r.font.size = Pt(8.8)
        r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)

    highlight_rows = highlight_rows or set()
    for r_idx, row_vals in enumerate(rows):
        row_cells = tbl.add_row().cells
        is_last_hi = highlight_last and (r_idx == len(rows) - 1)
        is_special = r_idx in highlight_rows
        for c_idx, val in enumerate(row_vals):
            c = row_cells[c_idx]
            c.text = str(val)
            c.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            set_cell_margins(c, top=75, bottom=75, left=110, right=110)
            r = c.paragraphs[0].runs[0]
            r.font.size = Pt(8.4)
            r.font.color.rgb = RGBColor(0x1E, 0x29, 0x3B)
            if is_last_hi:
                set_cell_bg(c, "E2E8F0")
                r.font.bold = True
            elif is_special:
                set_cell_bg(c, HIGHLIGHT_BG)
                r.font.bold = True
            elif r_idx % 2 == 1:
                set_cell_bg(c, SLATE_BG)

    sp = doc.add_paragraph()
    sp.paragraph_format.space_before = Pt(0)
    sp.paragraph_format.space_after = Pt(4)
    return tbl


def add_page_number_footer(section):
    footer = section.footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r1 = p.add_run("OSCC Histopathology AI · MAPS-Flagship (Models 110–112)   |   Page ")
    r1.font.size = Pt(8.5)
    r1.font.color.rgb = RGBColor(0x64, 0x74, 0x8B)
    fldSimple = OxmlElement("w:fldSimple")
    fldSimple.set(qn("w:instr"), "PAGE")
    p._p.append(fldSimple)


# -----------------------------------------------------------------------------
# Chart Generation (From Verified JSON Metrics)
# -----------------------------------------------------------------------------
def generate_benchmark_chart(m110_40, m110_20, m111_40, m111_20, m112_40, m112_20, overnight_summary) -> Path:
    out_path = FIG_DIR / "model112_benchmark_comparison.png"
    summary_map = {item["stage"]: item for item in overnight_summary}

    labels = [
        "Model 104.4\n(20X / 40X)",
        "Model 110\n(Unified 512-D)",
        "Model 111\n(Cross-Attn)",
        "Model 112\n(MAPS-Flagship)",
    ]
    acc_40 = [
        summary_map["Model_104_4_new40X"]["accuracy"] * 100.0,
        m110_40["accuracy"] * 100.0,
        m111_40["accuracy"] * 100.0,
        m112_40["accuracy"] * 100.0,
    ]
    f1_40 = [
        summary_map["Model_104_4_new40X"]["macro_f1"] * 100.0,
        m110_40["macro_f1"] * 100.0,
        m111_40["macro_f1"] * 100.0,
        m112_40["macro_f1"] * 100.0,
    ]
    acc_20 = [
        summary_map["Model_104_4_new20X"]["accuracy"] * 100.0,
        m110_20["accuracy"] * 100.0,
        m111_20["accuracy"] * 100.0,
        m112_20["accuracy"] * 100.0,
    ]
    f1_20 = [
        summary_map["Model_104_4_new20X"]["macro_f1"] * 100.0,
        m110_20["macro_f1"] * 100.0,
        m111_20["macro_f1"] * 100.0,
        m112_20["macro_f1"] * 100.0,
    ]

    x = np.arange(len(labels))
    width = 0.34

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=220)
    fig.patch.set_facecolor("#FFFFFF")

    for ax, acc, f1, title in [
        (ax1, acc_40, f1_40, "40X High-Power Multi-Collector Benchmark (2,899 Val Tiles)"),
        (ax2, acc_20, f1_20, "20X Wide-Field WSI Benchmark (2,552 Val Tiles)"),
    ]:
        b1 = ax.bar(x - width / 2, acc, width, label="Validation Accuracy (%)", color="#0F2544")
        b2 = ax.bar(x + width / 2, f1, width, label="Macro-F1 × 100 (%)", color="#0D9488")
        ax.set_title(title, fontsize=10.5, fontweight="bold", color="#0F2544", pad=10)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8.5)
        ax.set_ylim(74, 100)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(fontsize=8, frameon=True, loc="lower right")
        for bar in list(b1) + list(b2):
            h = bar.get_height()
            ax.annotate(f"{h:.2f}", xy=(bar.get_x() + bar.get_width() / 2, h),
                        xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=7.5, fontweight="bold")

    plt.tight_layout()
    plt.savefig(out_path, dpi=220)
    plt.close(fig)
    return out_path


def generate_training_curves_chart(m112_40, m112_20) -> Path:
    out_path = FIG_DIR / "model112_training_curves.png"
    h40 = m112_40["history"]
    h20 = m112_20["history"]

    ep40 = [e["epoch"] for e in h40]
    ep20 = [e["epoch"] for e in h20]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3), dpi=220)
    fig.patch.set_facecolor("#FFFFFF")

    # Panel 1: Accuracy & Macro-F1
    ax1.plot(ep40, [e["val_acc"] * 100 for e in h40], marker="o", lw=2.2, color="#0F2544", label="40X Val Accuracy (%)")
    ax1.plot(ep40, [e["val_f1"] * 100 for e in h40], marker="s", lw=2.0, linestyle="--", color="#0D9488", label="40X Macro-F1 × 100")
    ax1.plot(ep20, [e["val_acc"] * 100 for e in h20], marker="^", lw=2.0, color="#9B1C3D", label="20X Val Accuracy (%)")
    ax1.plot(ep20, [e["val_f1"] * 100 for e in h20], marker="d", lw=1.8, linestyle=":", color="#D97706", label="20X Macro-F1 × 100")
    ax1.set_title("Model 112 (MAPS-Flagship) Validation Metrics Across Epochs", fontsize=10.5, fontweight="bold", color="#0F2544")
    ax1.set_xlabel("Training Epoch", fontsize=9)
    ax1.set_ylabel("Score (%)", fontsize=9)
    ax1.set_xticks(ep40)
    ax1.set_ylim(68, 98)
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(fontsize=7.8, loc="lower right")

    # Panel 2: Train & Val Loss
    ax2.plot(ep40, [e["train_loss"] for e in h40], marker="o", lw=2.0, color="#0F2544", label="40X Train Loss")
    ax2.plot(ep40, [e["val_loss"] for e in h40], marker="s", lw=2.0, linestyle="--", color="#0D9488", label="40X Val Loss")
    ax2.plot(ep20, [e["train_loss"] for e in h20], marker="^", lw=2.0, color="#9B1C3D", label="20X Train Loss")
    ax2.plot(ep20, [e["val_loss"] for e in h20], marker="d", lw=1.8, linestyle=":", color="#D97706", label="20X Val Loss")
    ax2.set_title("Model 112 Loss Convergence (ArcFace + Multi-Prototype)", fontsize=10.5, fontweight="bold", color="#0F2544")
    ax2.set_xlabel("Training Epoch", fontsize=9)
    ax2.set_ylabel("MAPSFlagshipLoss", fontsize=9)
    ax2.set_xticks(ep40)
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(fontsize=7.8, loc="upper right")

    plt.tight_layout()
    plt.savefig(out_path, dpi=220)
    plt.close(fig)
    return out_path


# -----------------------------------------------------------------------------
# Main Document Builder
# -----------------------------------------------------------------------------
def main():
    m112_40 = json.loads((PROJECT_ROOT / "models" / "112_maps_flagship_cross_attn" / "model112_40X_metrics.json").read_text())
    m112_20 = json.loads((PROJECT_ROOT / "models" / "112_maps_flagship_cross_attn" / "model112_20X_metrics.json").read_text())
    m111_40 = json.loads((PROJECT_ROOT / "models" / "111_cross_attention_cluster_classifier" / "model111_40X_metrics.json").read_text())
    m111_20 = json.loads((PROJECT_ROOT / "models" / "111_cross_attention_cluster_classifier" / "model111_20X_metrics.json").read_text())
    m110_40 = json.loads((PROJECT_ROOT / "models" / "110_unified_cluster_classifier" / "model110_40X_metrics.json").read_text())
    m110_20 = json.loads((PROJECT_ROOT / "models" / "110_unified_cluster_classifier" / "model110_20X_metrics.json").read_text())
    overnight = json.loads((PROJECT_ROOT / "overnight_master_summary.json").read_text())

    bench_fig = generate_benchmark_chart(m110_40, m110_20, m111_40, m111_20, m112_40, m112_20, overnight)
    curves_fig = generate_training_curves_chart(m112_40, m112_20)

    doc = Document()
    for sec in doc.sections:
        sec.top_margin = Inches(0.72)
        sec.bottom_margin = Inches(0.72)
        sec.left_margin = Inches(0.72)
        sec.right_margin = Inches(0.72)
        sec.different_first_page_header_footer = True
        add_page_number_footer(sec)

    # Normal body font styling
    normal_style = doc.styles["Normal"]
    normal_style.font.name = "Calibri"
    normal_style.font.size = Pt(10.5)
    normal_style.font.color.rgb = RGBColor(0x1E, 0x29, 0x3B)

    # =========================================================================
    # COVER PAGE
    # =========================================================================
    p_kicker = doc.add_paragraph()
    p_kicker.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_kicker.paragraph_format.space_before = Pt(18)
    rk = p_kicker.add_run("COMPREHENSIVE RESEARCH & SYSTEM ENGINEERING TECHNICAL REPORT")
    rk.bold = True
    rk.font.size = Pt(10.5)
    rk.font.color.rgb = RGBColor(0x0D, 0x6E, 0x7A)

    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title.paragraph_format.space_before = Pt(8)
    p_title.paragraph_format.space_after = Pt(8)
    rt = p_title.add_run(
        "Automated Oral Squamous Cell Carcinoma (OSCC)\n"
        "Risk Stratification & Whole Slide Pattern Classification"
    )
    rt.bold = True
    rt.font.size = Pt(23)
    rt.font.color.rgb = RGBColor(0x0F, 0x25, 0x44)

    p_sub = doc.add_paragraph()
    p_sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_sub.paragraph_format.space_after = Pt(14)
    rs = p_sub.add_run(
        "MAPS-Flagship Architecture (Models 110 · 111 · 112)\n"
        "Tri-Branch Cross-Attention Fusion, TokenFiLM Modulation, ArcFace LesionMargin Geometry,\n"
        "512-D Riemannian Hypersphere Clustering & Clinical Glassmorphic WSI Web Platform"
    )
    rs.italic = True
    rs.font.size = Pt(11)
    rs.font.color.rgb = RGBColor(0x47, 0x55, 0x69)

    hero_img = PROJECT_ROOT / "apps" / "glass_oscc_web" / "static" / "hero_bg.jpg"
    if hero_img.exists():
        p_hero = doc.add_paragraph()
        p_hero.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_hero.paragraph_format.space_after = Pt(14)
        p_hero.add_run().add_picture(str(hero_img), width=Inches(6.35))

    # Team & Faculty Guides Metadata Table
    add_styled_table(
        doc,
        headers=["Project Role", "Names & Specifications"],
        rows=[
            ["Student Investigators", "Akshay G B  ·  Amrutha S G  ·  Anikethana Reddy J L  ·  Durgesh B"],
            ["Faculty Guides", "Prof. Divya B S  ·  Prof. Roopa"],
            ["Flagship System", "Model 112 (MAPS-Flagship: 95.27% Val Acc at 40X  |  90.56% Val Acc at 20X)"],
            ["Dataset Benchmark", "27,251 Multi-Collector Histopathology Tiles (14,493 @ 40X  +  12,758 @ 20X) across 7 Classes"],
            ["Compute & Deployment", "NVIDIA GeForce RTX 4070 Laptop GPU · PyTorch 2.14.1+cu126 · Air-Gapped Glassmorphic Web UI"],
        ],
        header_hex=NAVY_HEX,
        highlight_rows={2},
    )

    add_callout_box(
        doc,
        "Executive Headline Result",
        "Advancing from legacy single-path baselines (Model 1: 74.90%) and 3-class cascades (Model 4.3.2 / 9.3: 94.21%), "
        "the newly trained MAPS-Flagship (Model 112) achieves 95.27% validation accuracy (0.8886 Macro-F1) across the full "
        "7-class 40X multi-collector benchmark (2,899 unseen tiles) and 90.56% accuracy (0.8190 Macro-F1) on 20X WSI tiles, "
        "while Model 111 achieves 92.28% accuracy (0.8238 Macro-F1) at 20X and 95.10% at 40X.",
        accent_hex=TEAL_HEX,
    )

    doc.add_page_break()

    # =========================================================================
    # SECTION 1: EXECUTIVE SUMMARY & MASTER BENCHMARK LINEAGE
    # =========================================================================
    add_heading(doc, "1. Executive Summary & Architectural Evolution", level=1)
    doc.add_paragraph(
        "Histopathological risk stratification of Oral Squamous Cell Carcinoma (OSCC) demands simultaneous recognition of "
        "fine-grained nuclear atypia (high-power 40X fields) and broad invasive growth architecture (wide-field 20X WSIs). "
        "To resolve false alarms between cohesive tumor islands, pre-malignant epithelial dysplasia, non-cohesive micro-nests, "
        "and high-risk single-cell dispersive fronts without compromising slide artifact rejection, the project progressed "
        "through four major algorithmic generations culminating in Models 110, 111, and 112."
    )

    add_styled_table(
        doc,
        headers=["Model", "Zoom", "Classes", "Val Accuracy", "Macro-F1", "Architectural Breakthrough"],
        rows=[
            ["Model 1", "40X", "3 Classes", "74.90%", "0.6974", "Frozen Phikon ViT linear baseline"],
            ["Model 4.3.2", "40X", "3 Classes", "94.21%", "0.9427", "Gated Tri-Branch (Frozen ViT + Tuned ViT + TileCNN)"],
            ["Model 9.3", "40X", "3 Classes", "94.21%", "0.9431", "Multi-Prototype Metric Sub-Clustering (6 centroids)"],
            ["Model 104.4 (Legacy Set)", "20X", "7 Classes", "97.19%", "0.9747", "Legacy 2,850-tile screener; Multi-Class Focal Loss"],
            ["Model 109.4 (Legacy Set)", "20X", "5 Bio", "97.33%", "0.9750", "10-Centroid Hypersphere + OutlierRadiusGate"],
            ["Model 104.4 (27k Benchmark)", "20X / 40X", "7 Classes", "91.93% / 93.65%", "0.8191 / 0.8625", "Baseline Tri-Branch re-evaluated on E:\\OSCC_Dataset"],
            ["Model 110 (Unified 512-D)", "20X / 40X", "7 Classes", "91.42% / 94.03%", "0.8012 / 0.8580", "512-D Hypersphere Clustering + Post-Warmup Pruning"],
            ["Model 111 (Cross-Attn)", "20X / 40X", "7 Classes", "92.28% / 95.10%", "0.8238 / 0.8882", "8-Head Bidirectional Cross-Attention + Token Pool"],
            ["Model 112 (MAPS-Flagship)", "20X / 40X", "7 Classes", "90.56% / 95.27%", "0.8190 / 0.8886", "Cross-Attn + TokenFiLM + ArcFace + 512-D OOD Gate"],
        ],
        header_hex=NAVY_HEX,
        highlight_rows={7, 8},
    )

    p_bfig = doc.add_paragraph()
    p_bfig.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_bfig.add_run().add_picture(str(bench_fig), width=Inches(6.85))
    p_bcap = doc.add_paragraph("Figure 1: Side-by-side Validation Accuracy and Macro-F1 across Models 104.4, 110, 111, and 112 on the 27,251-tile multi-collector benchmark (40X and 20X).")
    p_bcap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_bcap.runs[0].italic = True
    p_bcap.runs[0].font.size = Pt(8.8)

    # =========================================================================
    # SECTION 2: MULTI-COLLECTOR DATASET & AUGMENTATION ENGINEERING
    # =========================================================================
    add_heading(doc, "2. Multi-Collector Dataset Curation (27,251 Tiles)", level=1)
    doc.add_paragraph(
        "To eliminate single-cohort bias and capture real inter-annotator variance, newly curated whole-slide patches from four "
        "collectors (Akshay G B, Amrutha S G, Anikethana Reddy J L, and Durgesh B) plus newly labeled epithelial dysplasia (ED) "
        "and normal oral mucosa archives were consolidated under E:\\OSCC_Dataset. Fixed stratified manifests (manifest_40X.csv "
        "and manifest_20X.csv) allocate 80% for balanced epoch training and hold out an untouched 20% validation set containing "
        "2,899 tiles at 40X and 2,552 tiles at 20X."
    )

    add_styled_table(
        doc,
        headers=["Class Label", "Clinical Interpretation", "40X Total", "40X Val (20%)", "20X Total", "20X Val (20%)"],
        rows=[
            ["dispersive", "High-Risk POI 4–5 Single-Cell / Cord Invasion", "245", "49", "79", "16"],
            ["noncohesive", "High-Risk Detached Micro-Nest Invasion", "575", "115", "479", "96"],
            ["cohesive", "Moderate-Risk Cohesive Tumor Sheets", "3,386", "677", "1,140", "228"],
            ["dysplasia", "Pre-Malignant Epithelial Atypia", "305", "61", "427", "86"],
            ["normal", "Benign Stratified Oral Mucosa", "395", "79", "322", "64"],
            ["no_feature", "Fibrovascular Stroma / Muscle / Inflammatory Field", "5,034", "1,007", "4,841", "968"],
            ["blank", "Empty Optical Glass / Slide Margin Background", "4,553", "911", "5,470", "1,094"],
            ["TOTAL COHORT", "7-Class Continuum (All Collectors Combined)", "14,493", "2,899", "12,758", "2,552"],
        ],
        header_hex=TEAL_HEX,
        highlight_last=True,
    )

    add_heading(doc, "2.1 Synced Geometric & Photometric Augmentation (D4 + Affine + Blur)", level=2)
    doc.add_paragraph(
        "Because neoplastic cells and mucosal polarity exhibit rotational invariance on glass slides, every training batch passes "
        "through an online synchronized augmentation pipeline prior to generating the 16 multi-scale ViT crops:\n"
        "  • Dihedral Group D4 Symmetries (RandomD4Transform): Uniform sampling across all 8 planar isometries (0°, 90°, 180°, 270° rotations, horizontal/vertical flips, and main/anti-diagonal transpositions).\n"
        "  • Continuous Geometric & Stain Perturbations: RandomAffine (±15° rotation, 10% translation), ColorJitter (brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1) to simulate H&E stain variance across scanning labs, and GaussianBlur (kernel=3×3, sigma=0.1–2.0).\n"
        "  • Balanced Epoch Sampling: Dynamically rebalances minority high-risk classes (dispersive, dysplasia, noncohesive) every epoch without altering the real unseen distribution in validation."
    )

    # =========================================================================
    # SECTION 3: ARCHITECTURES (MODELS 110, 111 & 112 MAPS-FLAGSHIP)
    # =========================================================================
    add_heading(doc, "3. Algorithmic Progression: Models 110 → 111 → 112 (MAPS-Flagship)", level=1)

    add_heading(doc, "3.1 Model 110: Unified 512-D Hypersphere + Tri-Branch Gating", level=2)
    doc.add_paragraph(
        "Model 110 bridges supervised classification (Model 104.4) and metric sub-clustering (Model 109.4) into a single network. "
        "A Tri-Branch backbone extracts pan-cancer Phikon-A (frozen ViT-Base), oral-adapted Phikon-B (top 4 transformer blocks unfrozen), "
        "and localized 4-stage TileCNN features, fusing them via a dynamic softmax gate before projecting into an L2-normalized "
        "512-D hypersphere (S^511). Following a 2-epoch warmup, training outliers exceeding mu + 2.5*sigma from their class prototype "
        "are softly down-weighted (weight = 0.05) to stabilize class manifolds."
    )

    add_heading(doc, "3.2 Model 111: Bidirectional Multi-Head Cross-Attention Fusion", level=2)
    doc.add_paragraph(
        "Rather than collapsing 16 sub-tile ViT embeddings via naive mean+max pooling, Model 111 preserves all 16 spatial tokens "
        "(grid 4×4 across 512×512). Learnable positional embeddings (pos_embed in R^{1×16×512}) align three parallel token streams "
        "passed through two BidirectionalCrossAttentionBlock stages (8 attention heads, dropout=0.15):\n"
        "  1. xattn_local_oral: Bidirectional cross-attention between TileCNN nuclear edges and oral-tuned Phikon-B tokens.\n"
        "  2. xattn_anchor_scale: Cross-attention anchoring the adapted oral stream against frozen pan-cancer Phikon-A representations.\n"
        "  3. AttentionTokenPool: Computes scalar importance weights across all 16 spatial regions for interpretable clinical saliency."
    )

    add_heading(doc, "3.3 Model 112 (MAPS-Flagship): TokenFiLM + ArcFace LesionMargin + OOD Gate", level=2)
    doc.add_paragraph(
        "Guided by faculty architecture design principles (MAPSNet integration), Model 112 upgrades Model 111 with three critical geometric enhancements:\n"
        "  • TokenFiLM Spatial Conditioning: Prior to attention pooling, Feature-wise Linear Modulation computes global token context "
        "to dynamically scale and shift every region: T_out = T_in * (gamma(mean(T)) + 1.0) + beta(mean(T)).\n"
        "  • LesionMarginLoss (fp32-Hardened ArcFace): Projects pooled embeddings to an L2-normalized 512-D hypersphere and enforces "
        "additive angular margin penalty (scale s = 30.0, margin m = 0.50 rad) exclusively during training, using leak-free cosine logits "
        "at validation and test inference.\n"
        "  • Multi-Prototype Pull/Push + OutlierRadiusGate512: Allocates 14 learnable centroids (2 per class), joins Label-Smoothed Cross-Entropy "
        "(smoothing = 0.1) with intra-class pull and inter-class push (lambda = 0.30), and calibrates class-wise cosine outlier bounds R_c = mu_c + 2.5*sigma_c."
    )

    add_callout_box(
        doc,
        "Inference Probability Fusion & Outlier Screening",
        "At inference, Models 110, 111, and 112 blend ArcFace/classification posteriors (weight 0.70) with multi-prototype manifold "
        "temperature softmax (tau = 0.25, weight 0.30). Simultaneously, OutlierRadiusGate512 checks whether the embedding's minimum "
        "cosine distance to all 14 prototypes exceeds the target class radius R_c, flagging folded tissue or optical artifacts.",
        accent_hex=CRIMSON_HEX,
        bg_hex="FFF1F2",
    )

    # =========================================================================
    # SECTION 4: QUANTITATIVE VALIDATION & VISUAL ANALYTICS
    # =========================================================================
    add_heading(doc, "4. Quantitative Validation Results & Analytics", level=1)
    doc.add_paragraph(
        "All Flagship models were trained on the NVIDIA RTX 4070 Laptop GPU under strict offline execution with ReduceLROnPlateau "
        "scheduling. Model 112 converged in 153.55 minutes (best epoch 9) at 40X and 134.86 minutes (best epoch 11) at 20X."
    )

    def build_cls_rows(mdata):
        rows = []
        rep = mdata["classification_report"]
        radii = mdata.get("outlier_gate_radii", {})
        for cname in mdata["classes"]:
            c = rep[cname]
            rad = f"{radii[cname]:.4f}" if cname in radii else "—"
            rows.append([cname, f"{c['precision']:.4f}", f"{c['recall']:.4f}", f"{c['f1-score']:.4f}", str(int(c["support"])), rad])
        for avg_key, lbl in [("macro avg", "Macro Average"), ("weighted avg", "Weighted Average")]:
            a = rep[avg_key]
            rows.append([lbl, f"{a['precision']:.4f}", f"{a['recall']:.4f}", f"{a['f1-score']:.4f}", str(int(a["support"])), "—"])
        return rows

    add_heading(doc, f"4.1 Model 112 (MAPS-Flagship 40X) — Acc: {m112_40['accuracy']*100:.2f}% | Macro-F1: {m112_40['macro_f1']:.4f}", level=2)
    add_styled_table(
        doc,
        headers=["Class Name", "Precision", "Recall", "F1-Score", "Val Support", "OOD Radius R_c"],
        rows=build_cls_rows(m112_40),
        header_hex=NAVY_HEX,
        highlight_rows={7, 8},
    )

    cm112_40 = PROJECT_ROOT / "models" / "112_maps_flagship_cross_attn" / "confusion_matrix_model112_40X.png"
    cl112_40 = PROJECT_ROOT / "models" / "112_maps_flagship_cross_attn" / "clusters_2d_model112_40X.png"
    if cm112_40.exists() and cl112_40.exists():
        p_img40 = doc.add_paragraph()
        p_img40.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r40 = p_img40.add_run()
        r40.add_picture(str(cm112_40), width=Inches(3.35))
        r40.add_picture(str(cl112_40), width=Inches(3.35))
        pc40 = doc.add_paragraph("Figure 2: Model 112 (40X) — Left: 7×7 Confusion Matrix (2,899 unseen tiles). Right: 2D PCA projection of the 512-D S^511 hypersphere & 14 learned sub-prototypes.")
        pc40.alignment = WD_ALIGN_PARAGRAPH.CENTER
        pc40.runs[0].italic = True
        pc40.runs[0].font.size = Pt(8.6)

    add_heading(doc, f"4.2 Model 112 (MAPS-Flagship 20X) — Acc: {m112_20['accuracy']*100:.2f}% | Macro-F1: {m112_20['macro_f1']:.4f}", level=2)
    add_styled_table(
        doc,
        headers=["Class Name", "Precision", "Recall", "F1-Score", "Val Support", "OOD Radius R_c"],
        rows=build_cls_rows(m112_20),
        header_hex=TEAL_HEX,
        highlight_rows={7, 8},
    )

    cm112_20 = PROJECT_ROOT / "models" / "112_maps_flagship_cross_attn" / "confusion_matrix_model112_20X.png"
    cl112_20 = PROJECT_ROOT / "models" / "112_maps_flagship_cross_attn" / "clusters_2d_model112_20X.png"
    if cm112_20.exists() and cl112_20.exists():
        p_img20 = doc.add_paragraph()
        p_img20.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r20 = p_img20.add_run()
        r20.add_picture(str(cm112_20), width=Inches(3.35))
        r20.add_picture(str(cl112_20), width=Inches(3.35))
        pc20 = doc.add_paragraph("Figure 3: Model 112 (20X) — Left: 7×7 Confusion Matrix (2,552 unseen tiles). Right: 20X 512-D Hypersphere cluster topology.")
        pc20.alignment = WD_ALIGN_PARAGRAPH.CENTER
        pc20.runs[0].italic = True
        pc20.runs[0].font.size = Pt(8.6)

    add_heading(doc, "4.3 Epoch Training Convergence & Cross-Model Comparison (110 vs 111 vs 112)", level=2)
    p_curv = doc.add_paragraph()
    p_curv.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_curv.add_run().add_picture(str(curves_fig), width=Inches(6.85))
    p_ccap = doc.add_paragraph("Figure 4: Model 112 validation accuracy, Macro-F1, and MAPSFlagshipLoss convergence trajectories across epochs 1–12 at 40X and 20X magnifications.")
    p_ccap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_ccap.runs[0].italic = True
    p_ccap.runs[0].font.size = Pt(8.6)

    cm111_40 = PROJECT_ROOT / "models" / "111_cross_attention_cluster_classifier" / "confusion_matrix_model111_40X.png"
    cm110_40 = PROJECT_ROOT / "models" / "110_unified_cluster_classifier" / "confusion_matrix_model110_40X.png"
    if cm111_40.exists() and cm110_40.exists():
        p_cmp = doc.add_paragraph()
        p_cmp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        rcmp = p_cmp.add_run()
        rcmp.add_picture(str(cm110_40), width=Inches(3.35))
        rcmp.add_picture(str(cm111_40), width=Inches(3.35))
        p_cmpcap = doc.add_paragraph("Figure 5: 40X Confusion Matrices — Left: Model 110 (94.03% Acc, 0.8580 F1). Right: Model 111 Cross-Attention (95.10% Acc, 0.8882 F1).")
        p_cmpcap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_cmpcap.runs[0].italic = True
        p_cmpcap.runs[0].font.size = Pt(8.6)

    # =========================================================================
    # SECTION 5: PRODUCTION WSI PIPELINE & GLASSMORPHIC WEB PLATFORM
    # =========================================================================
    add_heading(doc, "5. Automated WSI Mining Pipeline & Frosted-Glass Clinical Web UI", level=1)
    doc.add_paragraph(
        "Beyond offline model validation, the platform delivers two operational software systems engineered for pathologist interaction and dataset expansion:"
    )

    add_styled_table(
        doc,
        headers=["System Component", "Entry Point", "Core Capabilities"],
        rows=[
            ["Stage 1: WSI Tile Generator", "pipelines\\wsi_generator.py", "Memory-safe pyramidal TIFF/SVS ingestion via tifffile; dual-zoom 40X (512²) & 20X (1024²->512²) extraction with blank-glass filtering."],
            ["Stage 2: WSI Auto-Annotator", "pipelines\\wsi_annotator.py", "Batch CUDA inference sorting extracted patches into priority folders (01_dispersive .. 07_blank) + OutlierRadiusGate audit CSV."],
            ["Stage 3: Directory IQ Curator", "apps\\wsi_curator\\curator_app.py", "Human-in-the-loop probability-sorted active learning reviewer to verify rare dispersive & non-cohesive tiles before retraining."],
            ["Frosted-Glass Clinical Web App", "apps\\glass_oscc_web\\server.py", "Starlette + Uvicorn GPU inference server (port 8510) featuring translucent glass tiles, laser microscope + neural convergence loader, 4×4 spatial attention saliency overlay, 512-D OOD meter, and batched WSI Grid Scanner (3×3 to 8×8)."],
            ["One-Click Offline Launchers", "launch_glass_ui.bat  |  app2.py", "Air-gapped offline execution (HF_HUB_OFFLINE=1, TRANSFORMERS_OFFLINE=1) across Models 112, 111, 110, 104.4, 109.4, and 4.3.2."],
        ],
        header_hex=NAVY_HEX,
        highlight_rows={3},
    )

    # =========================================================================
    # SECTION 6: CONCLUSIONS & CLINICAL RECOMMENDATIONS
    # =========================================================================
    add_heading(doc, "6. Clinical Synthesis & Deployment Recommendations", level=1)
    doc.add_paragraph(
        "The experimental validation across 5,451 unseen test patches (2,899 @ 40X + 2,552 @ 20X) demonstrates strong synergy "
        "between multi-scale ViT representations, bidirectional cross-attention, and Riemannian metric clustering:\n"
        "  1. Primary 40X High-Power Flagship — Model 112 (MAPS-Flagship): Delivers the highest 40X accuracy (95.27%) and Macro-F1 (0.8886), "
        "with strong epithelial dysplasia F1 (0.9593) and cohesive sheet F1 (0.9483), alongside explainable 4×4 TokenFiLM spatial saliency.\n"
        "  2. Wide-Field 20X Screening — Model 111 vs Model 112: At 20X magnification, Model 111 achieves 92.28% accuracy / 0.8238 Macro-F1 "
        "(0.8159 F1 on noncohesive), while Model 112 achieves stronger precision on dispersive fronts (0.7333 vs 0.6667, dispersive F1 = 0.7097 vs 0.6452). "
        "Both checkpoints are exposed side-by-side in the web platform for complementary wide-field and high-power verification.\n"
        "  3. Reliable Anomaly Triage: Calibrated OutlierRadiusGate512 flagged only 0.41% of clean 40X validation tiles and 0.16% at 20X, "
        "preserving high sensitivity while protecting downstream slide summaries against optical artifacts."
    )

    doc.save(str(OUT_REPO_DOCX))
    doc.save(str(OUT_DESKTOP_DOCX))
    print(f"DOCX generated successfully:\n  - {OUT_REPO_DOCX}\n  - {OUT_DESKTOP_DOCX}")


if __name__ == "__main__":
    main()
