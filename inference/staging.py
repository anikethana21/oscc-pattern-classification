"""
Clinical WSI Invasive Pattern & Staging Pipeline (Offline)

Implements the exact clinical aggregation and decision tree:
  1. Sum tile probabilities across invasive classes only:
       S_C = sum(P(cohesive)), S_NC = sum(P(noncohesive)), S_D = sum(P(dispersive))
       S_invasive = S_C + S_NC + S_D
     (Dysplasia, Normal, No_Feature, Blank are excluded from this denominator)
  2. Pattern percentages:
       P_C = (S_C / S_invasive) * 100
       P_NC = (S_NC / S_invasive) * 100
       P_D = (S_D / S_invasive) * 100
  3. Final Decision Flow:
       - If invasive tumour detected:
           Dispersed >= 10%      -> Stage 3
           Else Non-cohesive >= 10% -> Stage 2
           Else                  -> Stage 1
       - Else (no invasive tumour detected):
           Dysplasia detected    -> Precancerous
           Else Normal detected  -> Normal
           Else                  -> Uncertain / insufficient tissue
"""
from __future__ import annotations

from typing import Iterable


def compute_wsi_clinical_staging(
    tile_records: Iterable[dict],
    invasive_prob_min_sum: float = 0.35,
) -> dict:
    """
    Accepts an iterable of per-tile prediction dicts, each containing either:
      - `cls`: predicted class string
      - `probs_map`: optional dict {cls_name: prob in [0, 1]}
      - `confidence`: fallback probability in [0, 100] when `probs_map` is absent
    Returns exact S_C, S_NC, S_D, S_invasive, P_C, P_NC, P_D, clinical_stage, and verdict color.
    """
    s_c = 0.0
    s_nc = 0.0
    s_d = 0.0

    cnt_c = 0
    cnt_nc = 0
    cnt_d = 0
    cnt_dys = 0
    cnt_norm = 0
    cnt_total = 0

    for t in tile_records:
        cnt_total += 1
        cls_name = str(t.get("cls", "")).lower()
        pmap = t.get("probs_map")

        if isinstance(pmap, dict) and pmap:
            s_c += float(pmap.get("cohesive", 0.0))
            s_nc += float(pmap.get("noncohesive", 0.0))
            s_d += float(pmap.get("dispersive", 0.0))
        else:
            # Fallback if only winning class/confidence was recorded
            conf = float(t.get("confidence", 0.0)) / 100.0
            if cls_name == "cohesive":
                s_c += conf
            elif cls_name == "noncohesive":
                s_nc += conf
            elif cls_name == "dispersive":
                s_d += conf

        if cls_name == "cohesive":
            cnt_c += 1
        elif cls_name == "noncohesive":
            cnt_nc += 1
        elif cls_name == "dispersive":
            cnt_d += 1
        elif cls_name == "dysplasia":
            cnt_dys += 1
        elif cls_name == "normal":
            cnt_norm += 1

    s_invasive = s_c + s_nc + s_d
    invasive_tiles = cnt_c + cnt_nc + cnt_d
    invasive_detected = (invasive_tiles >= 1) and (s_invasive >= invasive_prob_min_sum)

    if s_invasive > 1e-8:
        p_c = (s_c / s_invasive) * 100.0
        p_nc = (s_nc / s_invasive) * 100.0
        p_d = (s_d / s_invasive) * 100.0
    else:
        p_c = p_nc = p_d = 0.0

    if invasive_detected:
        if p_d >= 10.0:
            stage = "Stage 3"
            verdict = "STAGE 3 · HIGH-RISK DISPERSED INVASIVE OSCC"
            color = "#ff3b6b"
        elif p_nc >= 10.0:
            stage = "Stage 2"
            verdict = "STAGE 2 · NON-COHESIVE INVASIVE OSCC"
            color = "#ff7849"
        else:
            stage = "Stage 1"
            verdict = "STAGE 1 · COHESIVE INVASIVE OSCC"
            color = "#38bdf8"
    else:
        if cnt_dys >= 1:
            stage = "Precancerous"
            verdict = "PRECANCEROUS · EPITHELIAL DYSPLASIA DETECTED"
            color = "#f59e0b"
        elif cnt_norm >= 1:
            stage = "Normal"
            verdict = "NORMAL · BENIGN SQUAMOUS EPITHELIUM"
            color = "#10d9a0"
        else:
            stage = "Uncertain / insufficient tissue"
            verdict = "UNCERTAIN / INSUFFICIENT DIAGNOSTIC TISSUE"
            color = "#94a3b8"

    return {
        "clinical_stage": stage,
        "slide_verdict": verdict,
        "slide_color": color,
        "invasive_detected": invasive_detected,
        "S_C": round(s_c, 4),
        "S_NC": round(s_nc, 4),
        "S_D": round(s_d, 4),
        "S_invasive": round(s_invasive, 4),
        "P_C": round(p_c, 2),
        "P_NC": round(p_nc, 2),
        "P_D": round(p_d, 2),
        "tile_counts": {
            "cohesive": cnt_c,
            "noncohesive": cnt_nc,
            "dispersive": cnt_d,
            "dysplasia": cnt_dys,
            "normal": cnt_norm,
            "total": cnt_total,
        },
    }
