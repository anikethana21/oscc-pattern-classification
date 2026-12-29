import os
import sys
import json
import shutil
from pathlib import Path
from datetime import datetime

os.environ.setdefault("MPLBACKEND", "Agg")

from docx import Document
from docx.shared import Inches, Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH

DOCX_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = DOCX_DIR.parents[2]
M127_2_DIR = PROJECT_ROOT / "models" / "127.2_dual_scale_p3"
M127_1_DIR = PROJECT_ROOT / "models" / "127.1_dual_scale_val_loss"
M127_DIR = PROJECT_ROOT / "models" / "125_127_tri_branch_no_sphere"
DESK_REPORTS = Path(r"C:\Users\anike\Desktop\OSCC_Pattern_Classification\02_Individual_Model_Reports")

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


def _load_metrics(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def build_127_2_docx():
    m40 = _load_metrics(M127_2_DIR / "outputs_model127_2_40X" / "model127_2_40X_metrics.json")
    m20 = _load_metrics(M127_2_DIR / "outputs_model127_2_20X" / "model127_2_20X_metrics.json")
    if m40 is None and m20 is None:
        raise FileNotFoundError("No Model 127.2 metrics JSON found.")

    old40 = _load_metrics(M127_DIR / "outputs_model127_40X" / "model127_40X_metrics.json")
    old20 = _load_metrics(M127_DIR / "outputs_model127_20X" / "model127_20X_metrics.json")
    p2_40 = _load_metrics(M127_1_DIR / "outputs_model127_1_40X" / "model127_1_40X_metrics.json")
    p2_20 = _load_metrics(M127_1_DIR / "outputs_model127_1_20X" / "model127_1_20X_metrics.json")

    doc = Document()
    for sec in doc.sections:
        sec.top_margin = Inches(0.65)
        sec.bottom_margin = Inches(0.65)
        sec.left_margin = Inches(0.65)
        sec.right_margin = Inches(0.65)

    tp = doc.add_paragraph()
    tp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    rt = tp.add_run("MODEL 127.2 DUAL-SCALE (20X <-> 40X QUADRANTS)\nEARLY STOPPING PATIENCE=3 (MAX 10 EPOCHS, MIN 6) REPORT")
    rt.bold = True
    rt.font.size = Pt(15)
    rt.font.color.rgb = NAVY_RGB

    sp = doc.add_paragraph()
    sp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    rs = sp.add_run(
        "Team: Akshay G B, Amrutha S G, Anikethana Reddy J L, Durgesh B  |  Guides: Prof. Divya B S, Prof. Roopa\n"
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  |  EarlyStopping: monitor='0.55*ValAcc + 0.45*ValMacroF1', patience=3, min_epochs=6, max_epochs=10"
    )
    rs.font.size = Pt(9.0)
    rs.font.color.rgb = MUTED_RGB

    add_heading_styled(doc, "1. Early Stopping Comparison: Model 127 (p=5) vs. 127.1 (p=2) vs. 127.2 (p=3, Max 10)", level=1)
    rows = []
    for label, d in [
        ("Model 127 [40X] (p=5)", old40),
        ("Model 127.1 [40X] (p=2)", p2_40),
        ("Model 127.2 [40X] (p=3, max10)", m40),
        ("Model 127 [20X] (p=5)", old20),
        ("Model 127.1 [20X] (p=2)", p2_20),
        ("Model 127.2 [20X] (p=3, max10)", m20),
    ]:
        if not d:
            continue
        tm = d["test_metrics"]
        vm = d["val_metrics"]
        stopped = d.get("stopped_epoch")
        ep_info = f"Best Ep {d.get('best_epoch')}" + (f" / Stopped Ep {stopped}" if stopped else f" / Ran {len(d.get('history', []))} ep")
        rows.append([
            label,
            ep_info,
            f"{vm.get('loss', 0.0):.4f}",
            fmt_pct(tm["accuracy"]),
            fmt_pct(tm["macro_f1"]),
            fmt_pct(tm["weighted_f1"]),
            f"{tm['macro_roc_auc']:.4f}" if tm.get("macro_roc_auc") is not None else "N/A",
        ])
    add_styled_table(
        doc,
        ["Model Run", "Epochs / EarlyStop", "Best Val Loss", "Test Acc", "Test Macro-F1", "Test Weighted-F1", "Test ROC-AUC"],
        rows,
    )

    for tag, d in [("40X", m40), ("20X", m20)]:
        if not d:
            continue
        out_dir = M127_2_DIR / f"outputs_model127_2_{tag}"
        add_heading_styled(doc, f"2. Model 127.2 [{tag}] — Convergence & Locked Test Analysis", level=1)

        for img_name in [f"loss_vs_epochs_model127_2_{tag}.png", f"accuracy_vs_epochs_model127_2_{tag}.png"]:
            p = out_dir / img_name
            if p.exists():
                doc.add_picture(str(p), width=Inches(6.2))
                doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER

        tm = d["test_metrics"]
        rep = tm["classification_report"]
        crows = [[
            cname,
            fmt_pct(rep[cname]["f1-score"]),
            fmt_pct(rep[cname]["precision"]),
            fmt_pct(rep[cname]["recall"]),
            str(int(rep[cname]["support"])),
        ] for cname in CLASSES_7]
        add_styled_table(doc, ["Class", "F1-Score", "Precision", "Recall", "Support"], crows, header_hex=TEAL_HEX)

        cm_path = out_dir / f"confusion_matrix_model127_2_{tag}_test.png"
        if cm_path.exists():
            doc.add_picture(str(cm_path), width=Inches(4.9))
            doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER

    out_docx = DOCX_DIR / "OSCC_Model_127_2_DualScale_Patience3_Report.docx"
    doc.save(out_docx)
    print(f"[DOCX] Saved -> {out_docx}")
    if DESK_REPORTS.exists():
        shutil.copy2(out_docx, DESK_REPORTS / out_docx.name)
        print(f"[DOCX] Mirrored -> {DESK_REPORTS / out_docx.name}")


if __name__ == "__main__":
    build_127_2_docx()
