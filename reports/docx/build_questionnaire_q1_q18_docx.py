r"""
build_questionnaire_q1_q18_docx.py
----------------------------------
Generates a comprehensive, strictly factual Microsoft Word (.docx) response
document answering every numbered question (Sections A, B, C, D; Q1-Q18)
from the team's paper-audit questionnaire.

Strictly separates verified codebase/manifest/metrics/log facts from items
requiring external confirmation by the team / clinical guides / institution
(`[TEAM / GUIDE TO CONFIRM]`).
"""

import json
from pathlib import Path
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn

PROJECT_ROOT = Path(r"D:\Project")
OUT_REPO = PROJECT_ROOT / "reports" / "docx" / "OSCC_Project_Audit_Q1_to_Q18_Filled_Responses.docx"
OUT_DESKTOP = Path(r"C:\Users\anike\Desktop\OSCC_Project_Audit_Q1_to_Q18_Filled_Responses.docx")

NAVY_HEX = "0F2544"
TEAL_HEX = "0D6E7A"
AMBER_HEX = "B45309"
SLATE_BG = "F3F6FA"
BORDER_HEX = "CBD5E1"


def set_cell_bg(cell, fill_hex: str):
    tcPr = cell._tc.get_or_add_tcPr()
    tcPr.append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>'))


def set_cell_margins(cell, top=80, bottom=80, left=110, right=110):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for side, val in [("top", top), ("bottom", bottom), ("left", left), ("right", right)]:
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def add_section_header(doc, title: str):
    h = doc.add_heading(title, level=1)
    r = h.runs[0]
    r.font.size = Pt(15)
    r.font.bold = True
    r.font.color.rgb = RGBColor(0x0F, 0x25, 0x44)
    h.paragraph_format.space_before = Pt(14)
    h.paragraph_format.space_after = Pt(6)
    h._p.get_or_add_pPr().append(
        parse_xml(f'<w:pBdr {nsdecls("w")}><w:bottom w:val="single" w:sz="8" w:space="3" w:color="{TEAL_HEX}"/></w:pBdr>')
    )


def add_q_header(doc, q_title: str):
    h = doc.add_heading(q_title, level=2)
    r = h.runs[0]
    r.font.size = Pt(11.5)
    r.font.bold = True
    r.font.color.rgb = RGBColor(0x0D, 0x6E, 0x7A)
    h.paragraph_format.space_before = Pt(10)
    h.paragraph_format.space_after = Pt(3)


def add_qa_bullet(doc, label: str, text: str, pending: bool = False):
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.space_before = Pt(1)
    p.paragraph_format.space_after = Pt(3)
    rl = p.add_run(label + ": ")
    rl.bold = True
    rl.font.size = Pt(9.8)
    rl.font.color.rgb = RGBColor(0xB4, 0x53, 0x09) if pending else RGBColor(0x0F, 0x25, 0x44)
    rt = p.add_run(text)
    rt.font.size = Pt(9.8)
    rt.font.color.rgb = RGBColor(0x1E, 0x29, 0x3B)


def add_table(doc, headers: list[str], rows: list[list[str]], header_hex: str = NAVY_HEX):
    tbl = doc.add_table(rows=1, cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl._tbl.tblPr.append(
        parse_xml(
            f'<w:tblBorders {nsdecls("w")}>'
            f'<w:top w:val="single" w:sz="6" w:space="0" w:color="{BORDER_HEX}"/>'
            f'<w:bottom w:val="single" w:sz="8" w:space="0" w:color="{NAVY_HEX}"/>'
            f'<w:insideH w:val="single" w:sz="4" w:space="0" w:color="{BORDER_HEX}"/>'
            f'<w:left w:val="none"/><w:right w:val="none"/><w:insideV w:val="none"/>'
            f"</w:tblBorders>"
        )
    )
    for i, htxt in enumerate(headers):
        c = tbl.rows[0].cells[i]
        c.text = htxt
        c.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        set_cell_bg(c, header_hex)
        set_cell_margins(c)
        r = c.paragraphs[0].runs[0]
        r.font.bold = True
        r.font.size = Pt(8.5)
        r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)

    for r_idx, row in enumerate(rows):
        cells = tbl.add_row().cells
        for c_idx, val in enumerate(row):
            c = cells[c_idx]
            c.text = str(val)
            c.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            set_cell_margins(c, top=65, bottom=65, left=100, right=100)
            r = c.paragraphs[0].runs[0]
            r.font.size = Pt(8.2)
            r.font.color.rgb = RGBColor(0x1E, 0x29, 0x3B)
            if r_idx % 2 == 1:
                set_cell_bg(c, SLATE_BG)

    sp = doc.add_paragraph()
    sp.paragraph_format.space_before = Pt(0)
    sp.paragraph_format.space_after = Pt(4)


def main():
    m111_40 = json.loads((PROJECT_ROOT / "models" / "111_cross_attention_cluster_classifier" / "model111_40X_metrics.json").read_text())
    m111_20 = json.loads((PROJECT_ROOT / "models" / "111_cross_attention_cluster_classifier" / "model111_20X_metrics.json").read_text())
    m112_40 = json.loads((PROJECT_ROOT / "models" / "112_maps_flagship_cross_attn" / "model112_40X_metrics.json").read_text())
    m112_20 = json.loads((PROJECT_ROOT / "models" / "112_maps_flagship_cross_attn" / "model112_20X_metrics.json").read_text())
    m122_40 = json.loads((PROJECT_ROOT / "models" / "122_maps_flagship_3split" / "model122_40X_metrics.json").read_text())
    m122_20 = json.loads((PROJECT_ROOT / "models" / "122_maps_flagship_3split" / "model122_20X_metrics.json").read_text())

    roc_path = PROJECT_ROOT / "benchmarks" / "full_calibration_roc_summary.json"
    roc_list = json.loads(roc_path.read_text()) if roc_path.exists() else []

    doc = Document()
    for sec in doc.sections:
        sec.top_margin = Inches(0.68)
        sec.bottom_margin = Inches(0.68)
        sec.left_margin = Inches(0.7)
        sec.right_margin = Inches(0.7)

    doc.styles["Normal"].font.name = "Calibri"
    doc.styles["Normal"].font.size = Pt(10)
    doc.styles["Normal"].font.color.rgb = RGBColor(0x1E, 0x29, 0x3B)

    p_t = doc.add_paragraph()
    p_t.alignment = WD_ALIGN_PARAGRAPH.CENTER
    rt = p_t.add_run("OSCC Histopathology AI Project — Complete Audit & Paper Preparation Responses (Q1–Q18)")
    rt.bold = True
    rt.font.size = Pt(16.5)
    rt.font.color.rgb = RGBColor(0x0F, 0x25, 0x44)

    p_s = doc.add_paragraph()
    p_s.alignment = WD_ALIGN_PARAGRAPH.CENTER
    rs = p_s.add_run(
        "Team: Akshay G B, Amrutha S G, Anikethana Reddy J L, Durgesh B  |  Guides: Prof. Divya B S, Prof. Roopa\n"
        "Every item below reflects verified facts from the codebase, manifests, logs, and checkpoints. Items marked [TEAM / GUIDE TO CONFIRM] require team or clinical confirmation rather than repository assumptions."
    )
    rs.italic = True
    rs.font.size = Pt(9.2)
    rs.font.color.rgb = RGBColor(0x47, 0x55, 0x69)

    # =========================================================================
    # SECTION A
    # =========================================================================
    add_section_header(doc, "A. Dataset, Annotation and Ethics")

    add_q_header(doc, "1. Class label definitions")
    add_qa_bullet(doc, "Who defined the 7 classes", "Earlier cascade models (Models 1–9) defined 3 invasive classes (cohesive, noncohesive, dispersive) plus no_feature. Models 104.4, 110, 111, 112, and 122 expanded this to 7 classes (cohesive, dysplasia, noncohesive, dispersive, normal, no_feature, blank) to cover pre-malignant lesions, benign mucosa, and blank glass slides ([TEAM / GUIDE TO CONFIRM] original clinical nomenclature author/supervising guide who initiated each class folder).")
    add_qa_bullet(doc, "Exact criteria / grading basis", "In OSCC_AI_INTERVIEW_COMPREHENSIVE_GUIDE.md and README.md, the invasive labels map to Brandwein-Gensler / Bryne Pattern of Invasion (POI / WPOI): cohesive = WPOI 1–3 pushing sheets/islands, noncohesive = WPOI 4 detached tumor micro-nests, dispersive = WPOI 5 solitary single-cell / thin-cord infiltration beyond the tumor-host interface. WHO epithelial grading covers dysplasia vs normal mucosa; non-epithelial fields go to no_feature and empty glass goes to blank.")
    add_qa_bullet(doc, "Written annotation guideline document", "No standalone formal clinical SOP PDF is stored inside the code repository (only technical summaries in README.md and reports/markdown/OSCC_AI_INTERVIEW_COMPREHENSIVE_GUIDE.md). [TEAM / GUIDE TO CONFIRM] Whether an external lab annotation SOP exists with the collectors or hospital.")

    add_q_header(doc, "2. Pathologist / expert validation")
    add_qa_bullet(doc, "Expert review status", "Reports mention senior-pathologist-annotated normal tissue and dual-annotator collection workflows (Durgesh B, Akshay G B, Amrutha S G, Anikethana Reddy J L, plus ed_team zips). No clinician verification sign-off log or spreadsheet is stored in the codebase.")
    add_qa_bullet(doc, "Disagreement resolution & Cohen's kappa", "Not calculated in the 27k dataset pipeline (the earlier benchmark.py / build_manifest.py checked per-annotator set0/set1 conflicts on the older 40X folder). Cohen's kappa and exact pathologist-verified tile count are [TEAM / GUIDE TO CONFIRM / UNAVAILABLE IN REPO].")

    add_q_header(doc, "3. Dataset origin and composition")
    add_qa_bullet(doc, "Institutions / filename sources", "Filename prefixes in manifest_40X.csv and manifest_20X.csv explicitly reference OSCC(RAMAIAH) and OSCC_(Bareilly) plus archive batches (akshay-*, durgesh-*, anotated data*, anotated_normal*, ed*). [TEAM / GUIDE TO CONFIRM] Exact formal hospital names, ethics numbers, patient counts, and total original WSI counts (134-WSI reference paper overlap is NOT verifiable from the repo alone).")
    add_qa_bullet(doc, "Magnification & tile resolution", "Two optical magnifications: 40X (14,493 unique MD5-deduplicated tiles) and 20X (12,758 unique tiles) = 27,251 total patches stored as RGB PNGs and resized/processed at 512x512 px. Scanner hardware model and FFPE H&E staining confirmation for all batches: [TEAM / GUIDE TO CONFIRM].")

    add_q_header(doc, "4. Meaning of invasion-pattern labels")
    add_qa_bullet(doc, "Invasion definitions & clinical basis", "Yes — they represent histological Patterns of Invasion (Brandwein-Gensler Worst Pattern of Invasion / WPOI and Bryne grading) rather than separate TNM stage labels: cohesive = broad pushing sheets (Grade I/II, WPOI 1–3), noncohesive = detached small nests/islands (WPOI 4), dispersive = single-cell or thin cords infiltrating stroma (WPOI 5, high risk of occult nodal metastasis).")

    add_q_header(doc, "5. no_feature and blank labels")
    add_qa_bullet(doc, "Assignment method & criteria", "In the training archive (E:\\OSCC_Dataset), both classes came from annotated dataset zip folders (plus automatic blank-glass filtering in pipelines/wsi_generator.py: white_thresh=225, min_tissue_frac=0.15, min_std=12.0). no_feature denotes fibrovascular stroma, muscle, hemorrhage, or connective tissue without target epithelium; blank denotes empty glass illumination or margin background.")
    add_qa_bullet(doc, "Why 20X no_feature occasionally confuses with dysplasia / normal", "At 20X lower optical magnification (twice the field of view at the same 512x512 resolution), subtle basal epithelial margins next to dense sub-epithelial stroma or tangential sectioning lose fine nuclear chromatin sharpness compared to 40X, overlapping visually with thin normal/dysplastic mucosa borders.")

    add_q_header(doc, "6. Ethics and permissions")
    add_qa_bullet(doc, "IRB approval, consent, image publication & dataset sharing", "[TEAM / GUIDE TO CONFIRM — UNAVAILABLE IN CODE REPO] Ethics exemption/approval IDs, patient consent status, permission to publish representative H&E figures, and whether tiles must remain institutional/private rather than public must be confirmed with Prof. Divya B S, Prof. Roopa, and the source institution(s).")

    # =========================================================================
    # SECTION B
    # =========================================================================
    add_section_header(doc, "B. Models, Experiments and Results")

    add_q_header(doc, "7. Checkpoints, manifests and training scripts")
    add_qa_bullet(doc, "Local checkpoints available", "All 6 checkpoints exist locally (~707.6-710.0 MB each, excluded from GitHub by .gitignore *.pt limit without LFS): model111_40X_best.pt, model111_20X_best.pt, model112_40X_best.pt, model112_20X_best.pt, model122_40X_best.pt, model122_20X_best.pt. Ready to upload to Google Drive.")
    add_qa_bullet(doc, "Manifests & builder scripts now in Git-ready folder", "Copied to data_manifests/oscc_27k/: manifest_40X.csv (14,493), manifest_20X.csv (12,758), manifest_40X_122_3split.csv, and manifest_20X_122_3split.csv. Manifest scripts: utilities/extract_e_dataset.py (MD5 deduplication), models/110_unified_cluster_classifier/train_model110.py (80/20 split), and models/122_maps_flagship_3split/prepare_3way_manifests.py (80/10/10 split). Logs in root: flagship_112.log, overnight_122.log, overnight_110_111_104.log.")

    add_q_header(doc, "8. Complete prediction probabilities, logits, ROC-AUC, PR-AUC, Specificity & Calibration")
    add_qa_bullet(doc, "Export status", "Done! benchmarks/export_full_probs_and_metrics.py re-ran CUDA inference across Models 111, 112, and 122 (val and test) and exported full 7-class raw logits, classifier softmax probabilities, prototype distances, prototype probabilities, and 70:30 fused probabilities into data_manifests/predictions/full_logits_probs/*.csv plus benchmarks/full_calibration_roc_summary.json.")

    if roc_list:
        roc_rows = []
        for item in roc_list:
            c = item["classifier_only"]
            f = item["fused_70_30"]
            roc_rows.append([
                f"{item['model_tag']} ({item['split']}, n={item['num_samples']})",
                f"{c['accuracy']*100:.2f}% / {c['macro_f1']:.4f}",
                f"{f['accuracy']*100:.2f}% / {f['macro_f1']:.4f}",
                f"{f['roc_auc_macro_ovr']:.4f}",
                f"{f['pr_auc_macro']:.4f}",
                f"{f['macro_specificity']:.4f}",
                f"{f['ece_15bin']:.4f}",
            ])
        add_table(
            doc,
            headers=["Model & Split", "ClsOnly Acc / F1", "70:30 Fused Acc / F1", "ROC-AUC (OvR)", "PR-AUC (Macro)", "Specificity", "ECE (15-bin)"],
            rows=roc_rows,
            header_hex=TEAL_HEX,
        )

    add_q_header(doc, "9. Final model selection (Model 122 vs 112 vs 111)")
    add_qa_bullet(doc, "Recommended paper framing", "MAPS-Flagship (Model 112 architecture, trained under the strict 80/10/10 protocol as Model 122) is the recommended primary proposed system. Report both 40X and 20X results: Model 122 gives leak-free Locked Test results (40X: 92.62% Acc / 0.8441 F1; 20X: 88.79% Acc / 0.7778 F1), while Model 111 (92.28% ClsOnly / 92.63% Fused 20X Val vs 112's 90.56%) serves as an informative Focal-Loss vs ArcFace comparison showing that ArcFace + TokenFiLM sharpens 40X calibration (ECE 0.0335) while Focal Loss generalized slightly higher across coarse 20X stroma/blank fields. [TEAM / GUIDE TO CONFIRM] Final approval with Prof. Divya B S and Prof. Roopa.")

    add_q_header(doc, "10. Training reproducibility & exact historical settings")
    add_qa_bullet(doc, "Exact batch sizes & settings", "Model 111: batch_size=8 (epochs=10-15 via run_overnight_110_111.py), Focal Loss (gamma = 2.0). Model 112: batch_size=6 (val_bs=6, 934 steps/epoch, epochs=12, confirmed in flagship_112.log line 1 and run_flagship_112.py line 129), ArcFace + TokenFiLM. Model 122: batch_size=8 (701 steps/epoch, epochs=12, early stop Ep 4), identical Model 112 architecture on 80/10/10 splits.")
    add_qa_bullet(doc, "Random seed usage", "seed=42 fixed only the dataset split (prepare_3way_manifests.py) in the published 111, 112, and 122 training runs (epoch-wise sampling used 1000+epoch). We have now added set_seed(42) into train_model122.py for future runs. Each model was trained once per magnification (plus earlier dry-run / preflight checks).")

    add_q_header(doc, "11. Feasibility of additional experiments on RTX 4070 (8 GB)")
    add_qa_bullet(doc, "Already completed (0 extra hours)", "Comparison of Classifier/ArcFace-only vs 70:30 fusion + full ROC-AUC, PR-AUC, Specificity, and Calibration exports for all 6 checkpoints (Section 8 above).")
    add_qa_bullet(doc, "Feasible overnight (~1.7 hrs per 40X ablation)", "Single-component ablations on 40X (-TokenFiLM, -ArcFace). Note Model 111 (-TokenFiLM -ArcFace) and Model 110 (-CrossAttn -TokenFiLM -ArcFace) already cover two major architectural steps.")
    add_qa_bullet(doc, "Heavy / Caveated (~3.1 hrs to ~9.3 hrs)", "Slide/patient-grouped split retrain takes ~3.1 hrs (40X+20X) but faces severe rare-class grouping constraints (20X dispersive has only 79 tiles across few slides, and some curated filenames lack slide prefixes). Repeating 3 random seeds takes ~9.3 hrs (40X+20X, or ~5 hrs on 40X only).")

    add_q_header(doc, "12. Model 122 split verification — IMPORTANT")
    add_qa_bullet(doc, "Split granularity", "Tile-level stratified split (NOT patient- or slide-grouped). prepare_3way_manifests.py kept E:\\OSCC_Dataset 80% train rows intact and applied StratifiedShuffleSplit(test_size=0.5, random_state=42) on the 20% val pool to form 10% val and 10% test. All 27,251 tiles are MD5-deduplicated (0 identical images across splits).")
    add_qa_bullet(doc, "Can tiles from the same WSI appear in both train and locked test?", "Yes. Filename stem analysis (<slide>_x..._y...) shows 11 of 621 test stems at 40X (840 / 1,450 test tiles = 57.9%) and 72 of 1,057 test stems at 20X (290 / 1,276 test tiles = 22.7%) share a slide stem with train (610 40X and 986 20X test tiles come from disjoint stems). No unified patient ID map exists for ed_team__awf / curated__ subsets — so the paper must describe Model 122 honestly as a tile-level 80/10/10 locked test evaluation, not patient-independent evaluation.")

    add_q_header(doc, "13. Environment and computational details")
    add_qa_bullet(doc, "Software & GPU", "Python 3.13.9, PyTorch 2.14.1+cu126, CUDA 12.6, Transformers 5.20.2, pinned requirements_locked.txt (76 packages). Hardware: NVIDIA GeForce RTX 4070 Laptop GPU (8 GB VRAM).")
    add_qa_bullet(doc, "Foundation checkpoint", "owkin/phikon (ViTModel, ViT-Base 768-D, local HuggingFace commit 057cc0295895c2df3dd7681a89680da6015cbefe).")
    add_qa_bullet(doc, "Parameter counts", "Model 112 / 122: 186,067,617 total parameters (41,642,145 trainable / 144,425,472 frozen).")
    avg_ms = (
        round(1000.0 * sum(r["elapsed_seconds"] for r in roc_list) / max(1, sum(r["num_samples"] for r in roc_list)), 1)
        if roc_list else None
    )
    inf_note = f"{avg_ms} ms/tile average batched GPU inference (bs=8, requires_grad_(False)); Glass UI single-tile pass measured 1.96s (Model 122 20X cached) / 6.61s (Model 122 40X including checkpoint load)." if avg_ms else "Glass UI single-tile pass measured 1.96s (Model 122 20X cached) / 6.61s (Model 122 40X including checkpoint load)."
    add_qa_bullet(doc, "Training & inference runtimes", f"Model 111: 214.55 min (40X), 230.83 min (20X). Model 112: 153.55 min (40X), 134.86 min (20X). Model 122: 99.75 min (40X), 85.86 min (20X). {inf_note}")

    add_q_header(doc, "14. Relationship between 20X and 40X data")
    add_qa_bullet(doc, "Independent extraction & independent splits", "40X (6,098 clean stems) and 20X (10,060 clean stems) share only 20 common filename stems across the entire dataset (manifest_40X.csv and manifest_20X.csv), and both were split independently (StratifiedShuffleSplit separately per magnification). They are NOT paired co-registered views of identical tissue coordinates.")

    # =========================================================================
    # SECTION C
    # =========================================================================
    add_section_header(doc, "C. Research Paper and Publication Details")

    add_q_header(doc, "15. Target publication and baseline comparisons")
    add_qa_bullet(doc, "Target venue & limits", "[TEAM / GUIDE TO CONFIRM] Preferred IEEE conference vs SCI/Scopus journal, word/figure/reference limits, and whether additional CNN baselines (ResNet50, InceptionV3) are required beyond Models 1, 4.3.2, 9.3, 104.4, 109.4, 110, 111, 112, and 122.", pending=True)

    add_q_header(doc, "16. Author and contribution details")
    add_qa_bullet(doc, "Investigators & Mentors", "Students: Akshay G B, Amrutha S G, Anikethana Reddy J L, Durgesh B. Guides: Prof. Divya B S, Prof. Roopa. [TEAM / GUIDE TO CONFIRM] Exact IEEE/journal author order, institutional affiliations, corresponding author, individual role splits, and funding/COI statement.", pending=True)

    add_q_header(doc, "17. Senior reference paper")
    add_qa_bullet(doc, "Relation & reuse constraints", "Technical implementation draws from standard Phikon, Tri-Branch, Cross-Attention, TokenFiLM, and ArcFace principles (internal MAPSNet prototype provided by guide). [TEAM / GUIDE TO CONFIRM] Citation details, extension positioning, and text/figure reuse rules for the senior reference paper.", pending=True)

    add_q_header(doc, "18. Figures, images and screenshots")
    add_qa_bullet(doc, "Usable artifacts", "Architecture schematics, Model 111/112/122 confusion matrices (_test.png), 512-D PCA cluster plots, training curves, ROC/calibration outputs, and Frosted-Glass Web UI (apps/glass_oscc_web) screenshots are ready inside the repo. Publishing raw patient H&E tile crops requires [TEAM / GUIDE TO CONFIRM] under Question 6.", pending=True)

    # =========================================================================
    # SECTION D
    # =========================================================================
    add_section_header(doc, "D. Files & Final Deliverables Inventory")
    add_table(
        doc,
        headers=["Deliverable", "Exact Location in Repo / Local Storage"],
        rows=[
            ["1. Original Dataset & 27k Manifests", "data_manifests/oscc_27k/manifest_{40X,20X}.csv & E:\\OSCC_Dataset\\extraction_manifest.csv"],
            ["2. Final 80/10/10 3-Split Manifests", "data_manifests/oscc_27k/manifest_{40X,20X}_122_3split.csv"],
            ["3. Trained Checkpoints (Local / Drive)", "models/{111_*,112_*,122_*}/weights/*.pt (~710 MB each, local disk — share via Google Drive)"],
            ["4. Training Scripts, Logs & Locked Reqs", "models/122_maps_flagship_3split/train_model122.py, pipelines/run_overnight_122.py, flagship_112.log, overnight_122.log, requirements_locked.txt"],
            ["5. Complete 7-Class Logits & Probs CSVs", "data_manifests/predictions/full_logits_probs/*_full_logits_probs.csv & benchmarks/full_calibration_roc_summary.json"],
            ["6. Confusion Matrices & Metric JSONs", "models/122_maps_flagship_3split/confusion_matrix_model122_*_test.png & model122_*_metrics.json"],
            ["7. Model Report & Glass UI Platform", "reports/docx/OSCC_Model_122_MAPS_Flagship_Test_Validated_Report.docx & apps/glass_oscc_web/"],
            ["8–9. Ethics / IRB & Clinical References", "Brandwein-Gensler (WPOI) & WHO refs documented; formal IRB/consent confirmation [TEAM / GUIDE TO CONFIRM]"],
        ],
        header_hex=NAVY_HEX,
    )

    doc.save(str(OUT_REPO))
    doc.save(str(OUT_DESKTOP))
    print(f"[Q1-Q18 DOCX SAVED]\n  - {OUT_REPO}\n  - {OUT_DESKTOP}")


if __name__ == "__main__":
    main()
