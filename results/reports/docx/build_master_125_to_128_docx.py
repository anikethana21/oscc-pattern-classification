import os
import re
import sys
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

DOCX_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = DOCX_DIR.parents[1]
SUITE_125_127 = PROJECT_ROOT / "models" / "125_127_tri_branch_no_sphere"
SUITE_128 = PROJECT_ROOT / "models" / "128_dual_scale_token_film"
CHARTS_DIR = DOCX_DIR / "charts_master_125_128"
DESKTOP_DIR = Path(r"C:\Users\anike\Desktop")

sys.path.insert(0, str(DOCX_DIR))
from build_reports_125_126_127_docx import (
    NAVY_HEX,
    TEAL_HEX,
    CRIMSON_HEX,
    NAVY_RGB,
    TEAL_RGB,
    DARK_RGB,
    MUTED_RGB,
    add_heading_styled,
    add_callout,
    add_styled_table,
    fmt_pct,
)

# Crucial clinical ordering first
CLASSES_CLINICAL_ORDER = [
    "dispersive",
    "noncohesive",
    "cohesive",
    "dysplasia",
    "normal",
    "no_feature",
    "blank",
]

CRUCIAL_INVASIVE = ["dispersive", "noncohesive", "cohesive"]

RUN_SPECS = [
    (
        "125_40X",
        "Model 125 [40X]",
        "Tri-Branch + X-Attn + Gate (D4, No Sphere)",
        SUITE_125_127 / "outputs_model125_40X" / "model125_40X_metrics.json",
        SUITE_125_127 / "outputs_model125_40X" / "confusion_matrix_model125_40X_test.png",
    ),
    (
        "125_20X",
        "Model 125 [20X]",
        "Tri-Branch + X-Attn + Gate (D4, No Sphere)",
        SUITE_125_127 / "outputs_model125_20X" / "model125_20X_metrics.json",
        SUITE_125_127 / "outputs_model125_20X" / "confusion_matrix_model125_20X_test.png",
    ),
    (
        "126_40X",
        "Model 126 [40X]",
        "1:1 Balanced + Heavy Aug + Latent SMOTE (No Sphere)",
        SUITE_125_127 / "outputs_model126_40X" / "model126_40X_metrics.json",
        SUITE_125_127 / "outputs_model126_40X" / "confusion_matrix_model126_40X_test.png",
    ),
    (
        "126_20X",
        "Model 126 [20X]",
        "1:1 Balanced + Heavy Aug + Latent SMOTE (No Sphere)",
        SUITE_125_127 / "outputs_model126_20X" / "model126_20X_metrics.json",
        SUITE_125_127 / "outputs_model126_20X" / "confusion_matrix_model126_20X_test.png",
    ),
    (
        "127_40X",
        "Model 127 [40X]",
        "Dual-Scale 1x20X <-> 4x40X Quadrants + Scale Gate",
        SUITE_125_127 / "outputs_model127_40X" / "model127_40X_metrics.json",
        SUITE_125_127 / "outputs_model127_40X" / "confusion_matrix_model127_40X_test.png",
    ),
    (
        "127_20X",
        "Model 127 [20X]",
        "Dual-Scale 1x20X <-> 4x40X Quadrants + Scale Gate",
        SUITE_125_127 / "outputs_model127_20X" / "model127_20X_metrics.json",
        SUITE_125_127 / "outputs_model127_20X" / "confusion_matrix_model127_20X_test.png",
    ),
    (
        "128_DUAL",
        "Model 128 [Dual 20X↔40X]",
        "Concat 17->33->66 + TokenFiLM + 14 Prototypes + OOD",
        SUITE_128 / "outputs_model128_DUAL" / "model128_DUAL_metrics.json",
        SUITE_128 / "outputs_model128_DUAL" / "confusion_matrix_model128_DUAL_test.png",
    ),
]


def parse_126_20x_early_history() -> list[dict]:
    """Recovers Epochs 1-8 for Model_126_20X from overnight_125_126_127.log."""
    log_path = PROJECT_ROOT / "overnight_125_126_127.log"
    if not log_path.exists():
        return []
    text = log_path.read_text(encoding="utf-8", errors="ignore")
    marker = "LAUNCHING Model_126_20X"
    pos = text.find(marker)
    if pos < 0:
        return []
    chunk = text[pos:]
    end_pos = chunk.find("LAUNCHING Model_127_40X")
    if end_pos > 0:
        chunk = chunk[:end_pos]
    pat = re.compile(
        r"\[Epoch (\d+)/12\] TrainLoss=([\d.]+) \| ValLoss=([\d.]+) \| "
        r"ValAcc=([\d.]+)% \| ValMacroF1=([\d.]+)%"
    )
    out = []
    for m in pat.finditer(chunk):
        out.append({
            "epoch": int(m.group(1)),
            "train_loss": float(m.group(2)),
            "val_loss": float(m.group(3)),
            "val_acc": float(m.group(4)) / 100.0,
            "val_macro_f1": float(m.group(5)) / 100.0,
        })
    return out


def load_runs() -> dict:
    runs = {}
    for key, label, desc, mpath, cm_png in RUN_SPECS:
        data = json.loads(mpath.read_text(encoding="utf-8"))
        hist = list(data.get("history", []))
        if key == "126_20X" and hist and hist[0]["epoch"] > 1:
            early = parse_126_20x_early_history()
            seen = {h["epoch"] for h in hist}
            merged = [h for h in early if h["epoch"] not in seen] + hist
            hist = sorted(merged, key=lambda x: x["epoch"])
        runs[key] = {
            "key": key,
            "label": label,
            "desc": desc,
            "metrics": data,
            "history": hist,
            "cm_png": cm_png if cm_png.exists() else None,
        }
    return runs


def get_train_stats(run: dict) -> dict:
    hist = run["history"]
    best_ep = int(run["metrics"].get("best_epoch", 1))
    if not hist:
        return {"init_loss": None, "best_loss": None, "final_loss": None, "epochs_run": 0}
    best_rec = next((h for h in hist if h.get("epoch") == best_ep), hist[-1])
    return {
        "init_loss": hist[0].get("train_loss"),
        "best_loss": best_rec.get("train_loss"),
        "final_loss": hist[-1].get("train_loss"),
        "epochs_run": len(hist),
    }


def class_tuple(run: dict, cls_name: str) -> tuple[float, float, float, float]:
    """Strict priority key: (F1, Precision, Recall, Overall Accuracy)."""
    tm = run["metrics"]["test_metrics"]
    crep = tm["classification_report"][cls_name]
    return (
        float(crep["f1-score"]),
        float(crep["precision"]),
        float(crep["recall"]),
        float(tm["accuracy"]),
    )


def crucial_invasive_tuple(run: dict) -> tuple[float, float, float, float]:
    """
    Mean of crucial invasive classes (dispersive, noncohesive, cohesive)
    sorted strictly by (F1 > Precision > Recall > Overall Accuracy).
    """
    tm = run["metrics"]["test_metrics"]
    rep = tm["classification_report"]
    f1_crucial = float(np.mean([rep[c]["f1-score"] for c in CRUCIAL_INVASIVE]))
    pr_crucial = float(np.mean([rep[c]["precision"] for c in CRUCIAL_INVASIVE]))
    rc_crucial = float(np.mean([rep[c]["recall"] for c in CRUCIAL_INVASIVE]))
    acc = float(tm["accuracy"])
    return (f1_crucial, pr_crucial, rc_crucial, acc)


def build_charts(runs: dict) -> dict:
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    paths = {}
    ordered_keys = [r[0] for r in RUN_SPECS]
    labels = [runs[k]["label"].replace("Model ", "M").replace(" [", "\n[") for k in ordered_keys]

    # 1. Crucial Invasive Classes (Dispersive, Non-Cohesive, Cohesive) F1 Chart
    x = np.arange(len(ordered_keys))
    w = 0.25
    fig, ax = plt.subplots(figsize=(10.5, 4.7), dpi=190)
    disp_f1 = [runs[k]["metrics"]["test_metrics"]["classification_report"]["dispersive"]["f1-score"] * 100 for k in ordered_keys]
    ncoh_f1 = [runs[k]["metrics"]["test_metrics"]["classification_report"]["noncohesive"]["f1-score"] * 100 for k in ordered_keys]
    coh_f1 = [runs[k]["metrics"]["test_metrics"]["classification_report"]["cohesive"]["f1-score"] * 100 for k in ordered_keys]

    b1 = ax.bar(x - w, disp_f1, w, label="Dispersive F1 (Crucial)", color="#DC2626")
    b2 = ax.bar(x, ncoh_f1, w, label="Non-Cohesive F1 (Crucial)", color="#F59E0B")
    b3 = ax.bar(x + w, coh_f1, w, label="Cohesive F1", color="#0F2744")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5, fontweight="bold")
    ax.set_ylim(0, 108)
    ax.set_ylabel("F1-Score (%)", fontweight="bold")
    ax.set_title("Crucial Invasive Classes F1 Comparison Across All Models (125–128)", fontsize=12, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", fontsize=8.5)
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}", ha="center", va="bottom", fontsize=7.2)
    plt.tight_layout()
    p1 = CHARTS_DIR / "crucial_invasive_f1.png"
    plt.savefig(p1, dpi=190)
    plt.close(fig)
    paths["crucial_f1"] = p1

    # 2. All-7-Class F1 Heatmap (Models x Classes)
    mat = np.zeros((len(ordered_keys), len(CLASSES_CLINICAL_ORDER)), dtype=np.float64)
    for i, k in enumerate(ordered_keys):
        rep = runs[k]["metrics"]["test_metrics"]["classification_report"]
        for j, cname in enumerate(CLASSES_CLINICAL_ORDER):
            mat[i, j] = rep[cname]["f1-score"] * 100.0

    fig, ax = plt.subplots(figsize=(10.2, 5.2), dpi=190)
    im = ax.imshow(mat, cmap="YlGnBu", vmin=45.0, vmax=100.0, aspect="auto")
    plt.colorbar(im, ax=ax, label="Locked Test F1-Score (%)")
    ax.set_xticks(range(len(CLASSES_CLINICAL_ORDER)))
    ax.set_xticklabels([c.upper() for c in CLASSES_CLINICAL_ORDER], fontsize=8.5, fontweight="bold", rotation=20, ha="right")
    ax.set_yticks(range(len(ordered_keys)))
    ax.set_yticklabels([runs[k]["label"] for k in ordered_keys], fontsize=8.5, fontweight="bold")
    ax.set_title("Per-Class Locked Test F1-Score Matrix (Highlighting Best Model Per Class)", fontsize=11.5, fontweight="bold", pad=10)

    col_max = mat.max(axis=0)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            is_best = abs(v - col_max[j]) < 1e-6
            txt = f"{v:.1f}%" + (" ★" if is_best else "")
            color = "white" if v >= 78.0 else "#0f172a"
            ax.text(j, i, txt, ha="center", va="center", color=color, fontsize=8, fontweight=("bold" if is_best else "normal"))
    plt.tight_layout()
    p2 = CHARTS_DIR / "per_class_f1_heatmap.png"
    plt.savefig(p2, dpi=190)
    plt.close(fig)
    paths["heatmap"] = p2

    # 3. Training Loss & Validation Accuracy Convergence Across All Models
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.4), dpi=190)
    palette = {
        "125_40X": "#0F2744",
        "125_20X": "#3B82F6",
        "126_40X": "#0D7A6F",
        "126_20X": "#10B981",
        "127_40X": "#DC2626",
        "127_20X": "#F59E0B",
        "128_DUAL": "#7C3AED",
    }
    for k in ordered_keys:
        hist = runs[k]["history"]
        if not hist:
            continue
        eps = [h["epoch"] for h in hist]
        ax1.plot(eps, [h["train_loss"] for h in hist], marker="o", ms=3.2, lw=1.7, color=palette[k], label=runs[k]["label"].replace("Model ", "M"))
        ax2.plot(eps, [h["val_acc"] * 100.0 for h in hist], marker="o", ms=3.2, lw=1.7, color=palette[k], label=runs[k]["label"].replace("Model ", "M"))

    ax1.set_title("Training Loss Convergence (Models 125–128)", fontweight="bold")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Training Loss")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(fontsize=7.3, loc="upper right")

    ax2.set_title("Real Validation Accuracy Convergence (Models 125–128)", fontweight="bold")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Validation Accuracy (%)")
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(fontsize=7.3, loc="lower right")
    plt.tight_layout()
    p3 = CHARTS_DIR / "train_val_convergence_all.png"
    plt.savefig(p3, dpi=190)
    plt.close(fig)
    paths["convergence"] = p3
    return paths


def build_master_docx():
    runs = load_runs()
    charts = build_charts(runs)

    doc = Document()
    for sec in doc.sections:
        sec.top_margin = Inches(0.65)
        sec.bottom_margin = Inches(0.65)
        sec.left_margin = Inches(0.65)
        sec.right_margin = Inches(0.65)

    # Title
    tp = doc.add_paragraph()
    tp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    tp.paragraph_format.space_after = Pt(4)
    rt = tp.add_run("OSCC HISTOPATHOLOGY MASTER REPORT: MODELS 125, 126, 127 & 128\nF1-FIRST CRUCIAL INVASIVE RANKING, PER-CLASS CHAMPIONS & TRAINING TELEMETRY")
    rt.bold = True
    rt.font.size = Pt(15)
    rt.font.color.rgb = NAVY_RGB

    sp = doc.add_paragraph()
    sp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    sp.paragraph_format.space_after = Pt(8)
    rs = sp.add_run(
        "Team: Akshay G B, Amrutha S G, Anikethana Reddy J L, Durgesh B  |  "
        "Faculty Guides: Prof. Divya B S, Prof. Roopa\n"
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  |  Strict 80% Train / 10% Real Val / 10% Untouched Locked Real Test"
    )
    rs.font.size = Pt(9.2)
    rs.font.color.rgb = MUTED_RGB

    add_callout(
        doc,
        "Sorting & Evaluation Rule Applied (Friend's Crucial-Class Priority)",
        "Rather than ranking models solely by global accuracy or macro average (which can be inflated by background Blank/No_Feature classes), "
        "all primary rankings below sort strictly by:  F1-Score  >  Precision  >  Recall  >  Overall Accuracy, "
        "with explicit clinical emphasis on Dispersive, Non-Cohesive, and Cohesive invasive OSCC classes alongside Training Loss & Real Validation scores.",
    )

    # SECTION 1: CRUCIAL INVASIVE PRIORITY TABLE
    add_heading_styled(doc, "1. Crucial Invasive Priority Ranking (Dispersive, Non-Cohesive & Cohesive | F1 > Prec > Rec > Acc)", level=1)
    ranked_crucial = sorted(runs.values(), key=crucial_invasive_tuple, reverse=True)
    crucial_rows = []
    for rank, r in enumerate(ranked_crucial, start=1):
        f1_c, pr_c, rc_c, acc = crucial_invasive_tuple(r)
        rep = r["metrics"]["test_metrics"]["classification_report"]
        tr = get_train_stats(r)
        vm = r["metrics"]["val_metrics"]
        crucial_rows.append([
            f"#{rank}",
            r["label"],
            f"{f1_c*100:.2f}%",
            f"{pr_c*100:.2f}%",
            f"{rc_c*100:.2f}%",
            f"{rep['dispersive']['f1-score']*100:.2f}%",
            f"{rep['noncohesive']['f1-score']*100:.2f}%",
            f"{rep['cohesive']['f1-score']*100:.2f}%",
            f"{tr['best_loss']:.4f}" if tr["best_loss"] is not None else "N/A",
            fmt_pct(vm["accuracy"]),
            f"{acc*100:.2f}%",
        ])
    add_styled_table(
        doc,
        [
            "Rank",
            "Model",
            "Crucial Mean F1",
            "Crucial Prec",
            "Crucial Rec",
            "Dispersive F1",
            "Non-Coh F1",
            "Cohesive F1",
            "TrainLoss (BestEp)",
            "Real Val Acc",
            "Locked Test Acc",
        ],
        crucial_rows,
        header_hex=CRIMSON_HEX,
    )

    doc.add_picture(str(charts["crucial_f1"]), width=Inches(6.8))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER

    # SECTION 2: BEST MODEL PER CLASS MATRIX (ALL 7 CLASSES)
    add_heading_styled(doc, "2. Best Model Per Class Matrix (Which Model Wins Each Class? Ranked by F1 > Prec > Rec > Acc)", level=1)
    best_per_cls_rows = []
    for cname in CLASSES_CLINICAL_ORDER:
        ordered = sorted(runs.values(), key=lambda r: class_tuple(r, cname), reverse=True)
        w1, w2, w3 = ordered[0], ordered[1], ordered[2]
        f1_1, pr_1, rc_1, acc_1 = class_tuple(w1, cname)
        f1_2, pr_2, rc_2, _ = class_tuple(w2, cname)
        f1_3, _, _, _ = class_tuple(w3, cname)
        sup = int(w1["metrics"]["test_metrics"]["classification_report"][cname]["support"])
        tr1 = get_train_stats(w1)
        best_per_cls_rows.append([
            f"{cname.upper()}\n(n={sup})",
            f"{w1['label']}",
            f"{f1_1*100:.2f}%",
            f"{pr_1*100:.2f}%",
            f"{rc_1*100:.2f}%",
            f"{acc_1*100:.2f}%",
            f"{tr1['best_loss']:.4f}" if tr1["best_loss"] is not None else "N/A",
            f"2nd: {w2['label']} ({f1_2*100:.2f}% F1 / {pr_2*100:.1f}% P)\n3rd: {w3['label']} ({f1_3*100:.2f}% F1)",
        ])
    add_styled_table(
        doc,
        ["Class (Support)", "#1 Best Model", "Best F1", "Precision", "Recall", "Model Test Acc", "BestEp TrainLoss", "Runner-Up & 3rd Place"],
        best_per_cls_rows,
        header_hex=TEAL_HEX,
    )

    doc.add_picture(str(charts["heatmap"]), width=Inches(6.8))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER

    # SECTION 3: DEDICATED CRUCIAL CLASS RANKING TABLES (ALL 7 RUNS PER CRUCIAL CLASS)
    add_heading_styled(doc, "3. Individual Crucial-Class Leaderboards (All 7 Runs Ranked by F1 > Precision > Recall > Accuracy)", level=1)
    for cname, note in [
        ("dispersive", "Priority Class: Dispersive Invasive Cells (POI 4–5 / Stage 3 Driver)"),
        ("noncohesive", "Priority Class: Non-Cohesive Invasive Micro-Nests (Stage 2 Driver)"),
        ("cohesive", "Priority Class: Cohesive Invasive Tumour Sheets (Stage 1 Driver)"),
    ]:
        add_heading_styled(doc, note, level=2)
        ordered = sorted(runs.values(), key=lambda r: class_tuple(r, cname), reverse=True)
        rows = []
        for idx, r in enumerate(ordered, start=1):
            f1_v, pr_v, rc_v, acc_v = class_tuple(r, cname)
            tr = get_train_stats(r)
            vm = r["metrics"]["val_metrics"]
            rows.append([
                f"#{idx}",
                r["label"],
                f"{f1_v*100:.2f}%",
                f"{pr_v*100:.2f}%",
                f"{rc_v*100:.2f}%",
                f"{acc_v*100:.2f}%",
                f"Ep {r['metrics'].get('best_epoch')}",
                f"{tr['best_loss']:.4f}" if tr["best_loss"] is not None else "N/A",
                fmt_pct(vm["accuracy"]),
            ])
        add_styled_table(
            doc,
            ["Rank", "Model", "F1-Score", "Precision", "Recall", "Overall Test Acc", "Best Ep", "Best TrainLoss", "Real Val Acc"],
            rows,
            header_hex=NAVY_HEX,
        )

    # SECTION 4: FULL TRAINING SCORE + OVERALL VALIDATION & LOCKED TEST TABLE
    add_heading_styled(doc, "4. Complete Training, Validation & Locked Test Summary (Models 125–128)", level=1)
    full_rows = []
    for k, _, _, _, _ in RUN_SPECS:
        r = runs[k]
        tr = get_train_stats(r)
        vm = r["metrics"]["val_metrics"]
        tm = r["metrics"]["test_metrics"]
        full_rows.append([
            r["label"],
            f"Ep {r['metrics'].get('best_epoch')} / {tr['epochs_run']}",
            f"{tr['init_loss']:.4f} -> {tr['best_loss']:.4f} -> {tr['final_loss']:.4f}" if tr["init_loss"] is not None else "N/A",
            f"{fmt_pct(vm['accuracy'])} / {fmt_pct(vm['macro_f1'])}",
            fmt_pct(tm["accuracy"]),
            fmt_pct(tm["macro_f1"]),
            fmt_pct(tm["weighted_f1"]),
            f"{tm.get('macro_roc_auc', 0):.4f} / {tm.get('macro_pr_auc', 0):.4f}",
            f"{tm.get('macro_specificity', 0)*100:.2f}% / {tm.get('ece_15', 0):.4f}",
            f"{r['metrics'].get('peak_vram_mb')} MB",
        ])
    add_styled_table(
        doc,
        [
            "Model",
            "Best/Total Ep",
            "TrainLoss (Ep1 -> Best -> Last)",
            "Real Val (Acc / MacroF1)",
            "Locked Test Acc",
            "Macro-F1",
            "Weighted-F1",
            "ROC-AUC / PR-AUC",
            "Spec / ECE-15",
            "Peak VRAM",
        ],
        full_rows,
    )

    doc.add_picture(str(charts["convergence"]), width=Inches(6.8))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER

    # SECTION 5: ALL 7 INDIVIDUAL MODEL CLASS BREAKDOWNS & CONFUSION MATRICES
    add_heading_styled(doc, "5. Complete Per-Model 7-Class Reports & Locked Test Confusion Matrices", level=1)
    for k, _, _, _, _ in RUN_SPECS:
        r = runs[k]
        m = r["metrics"]
        tm = m["test_metrics"]
        ds = m["dataset_splits"]
        add_heading_styled(doc, f"{r['label']} — {r['desc']}", level=2)
        p = doc.add_paragraph()
        p.add_run(
            f"Best Epoch: {m.get('best_epoch')} | Splits (Train / Real Val / Locked Test): {ds['train_pool']} / {ds['val_real']} / {ds['test_real']} | "
            f"Test Acc: {fmt_pct(tm['accuracy'])} | Macro-F1: {fmt_pct(tm['macro_f1'])} | ROC-AUC: {tm.get('macro_roc_auc', 0):.4f}"
        ).font.size = Pt(9)
        if k == "128_DUAL":
            p.add_run(f" | OOD Radius R={m.get('ood_threshold')} (Flagged={tm.get('ood_flagged_pct')}%)").font.size = Pt(9)

        rep = tm["classification_report"]
        c_rows = []
        for cname in CLASSES_CLINICAL_ORDER:
            cs = rep[cname]
            c_rows.append([
                cname,
                fmt_pct(cs["f1-score"]),
                fmt_pct(cs["precision"]),
                fmt_pct(cs["recall"]),
                str(int(cs["support"])),
            ])
        add_styled_table(doc, ["Class", "F1-Score (Priority 1)", "Precision (Priority 2)", "Recall (Priority 3)", "Real Test Support"], c_rows, header_hex=TEAL_HEX)

        if r["cm_png"]:
            doc.add_picture(str(r["cm_png"]), width=Inches(4.7))
            doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER

    out_docx = DOCX_DIR / "OSCC_Models_125_to_128_Master_Comparative_Report.docx"
    doc.save(out_docx)
    print(f"[MASTER DOCX] Saved -> {out_docx}")
    try:
        DESKTOP_DIR.mkdir(parents=True, exist_ok=True)
        desk = DESKTOP_DIR / "OSCC_Models_125_to_128_Master_Comparative_Report.docx"
        shutil.copy2(out_docx, desk)
        print(f"[MASTER DOCX] Mirrored -> {desk}")
    except Exception as exc:
        print(f"[MASTER DOCX] Desktop copy warning: {exc}")


if __name__ == "__main__":
    build_master_docx()
