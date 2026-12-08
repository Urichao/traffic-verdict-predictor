"""實務行情統計、判決原文詳情檢視與智慧缺漏欄位引導模組。

提供三大增強功能（對應前端與 API 共同使用）：
1. 歷年同類傷勢「精神慰撫金」實務行情分位數（P10 / P25 / P50 / P75 / P90）統計與請求落點評析
2. 相似歷史判決之主文／法院判斷重點擷取與司法院裁判書系統直達連結
3. 智慧缺漏欄位引導（主動偵測使用者未填寫但影響判賠精準度的關鍵資訊並提供跳轉目標）
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any
from urllib.parse import quote

import numpy as np
import pandas as pd

import config
from parsing.extract_rules import INJURY_LEVEL_NAMES

BENCHMARKS_PATH = config.ARTIFACT_DIR / "benchmarks.json"

# 預設備援分位數（統計自 2026 年 1–7 月 12,174 筆真實判決中之 950 筆核定慰撫金案件）
FALLBACK_BENCHMARKS: dict[str, dict[str, Any]] = {
    "0": {"level": 0, "name": INJURY_LEVEL_NAMES[0], "count": 105, "p10": 10000, "p25": 15000, "p50": 60000, "p75": 150000, "p90": 300000, "mean": 142638},
    "1": {"level": 1, "name": INJURY_LEVEL_NAMES[1], "count": 215, "p10": 9000, "p25": 15000, "p50": 30000, "p75": 57500, "p90": 100000, "mean": 47205},
    "2": {"level": 2, "name": INJURY_LEVEL_NAMES[2], "count": 469, "p10": 34000, "p25": 80000, "p50": 150000, "p75": 250000, "p90": 400000, "mean": 198714},
    "3": {"level": 3, "name": INJURY_LEVEL_NAMES[3], "count": 97, "p10": 100000, "p25": 200000, "p50": 400000, "p75": 1000000, "p90": 1320000, "mean": 573918},
    "4": {"level": 4, "name": INJURY_LEVEL_NAMES[4], "count": 64, "p10": 400000, "p25": 400000, "p50": 1200000, "p75": 1500000, "p90": 2000000, "mean": 1117500},
}


def judicial_url_for_jid(jid: str) -> str:
    """組合司法院法學資料檢索系統（裁判書查詢）單筆判決直達網址。"""
    clean = (jid or "").strip()
    if not clean:
        return "https://judgment.judicial.gov.tw/FJUD/default.aspx"
    return "https://judgment.judicial.gov.tw/FJUD/data.aspx?ty=JD&id=" + quote(clean, safe=",")


def extract_court_key_excerpt(court_text: str, max_len: int = 500) -> str:
    """從「本院之判斷」優先截取精神慰撫金或與有過失審酌段落作為精簡預覽。"""
    t = (court_text or "").strip()
    if not t:
        return ""
    for pat in (
        r"(?:精神)?慰撫金",
        r"與有過失|過失相抵",
        r"綜上|基上|從而",
    ):
        m = re.search(pat, t)
        if m:
            start = max(0, m.start() - 40)
            snippet = t[start : start + max_len].strip()
            prefix = "…" if start > 0 else ""
            suffix = "…" if start + max_len < len(t) else ""
            return f"{prefix}{snippet}{suffix}"
    return (t[:max_len] + "…") if len(t) > max_len else t


def compute_consolation_benchmarks(
    cases_path: Path = config.CASES_PATH,
    save_path: Path | None = BENCHMARKS_PATH,
) -> dict[str, dict[str, Any]]:
    """從真實判決資料集計算各傷勢等級（0–4）之精神慰撫金實務分位數。"""
    if not cases_path.exists():
        if save_path and save_path.exists():
            return json.loads(save_path.read_text(encoding="utf-8"))
        return dict(FALLBACK_BENCHMARKS)

    df = pd.read_parquet(cases_path, columns=["injury_level", "awarded_consolation"])
    valid = df[df["awarded_consolation"].notna() & (df["awarded_consolation"] > 0)]
    out: dict[str, dict[str, Any]] = {}
    for lv in range(5):
        sub = valid[valid["injury_level"] == lv]["awarded_consolation"].astype(float)
        if len(sub) >= 5:
            p10, p25, p50, p75, p90 = [int(round(v)) for v in np.percentile(sub, [10, 25, 50, 75, 90])]
            out[str(lv)] = {
                "level": lv,
                "name": INJURY_LEVEL_NAMES.get(lv, f"等級 {lv}"),
                "count": int(len(sub)),
                "p10": p10,
                "p25": p25,
                "p50": p50,
                "p75": p75,
                "p90": p90,
                "mean": int(round(float(sub.mean()))),
            }
        else:
            out[str(lv)] = dict(FALLBACK_BENCHMARKS[str(lv)])

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        save_path.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return out


def load_benchmarks() -> dict[str, dict[str, Any]]:
    if BENCHMARKS_PATH.exists():
        try:
            return json.loads(BENCHMARKS_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
    return compute_consolation_benchmarks()


def build_consolation_benchmark_view(
    injury_level: int,
    predicted_consolation: int,
    claim_consolation: int,
    benchmarks: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any] | None:
    """回傳指定傷勢等級之實務行情分布資料與原告開價落點評析。"""
    lv = int(injury_level or 0)
    # 無人傷純財損且未請求慰撫金時，不顯示慰撫金行情條（民法第 195 條僅適用人身傷害）
    if lv == 0 and int(claim_consolation or 0) <= 0 and int(predicted_consolation or 0) <= 0:
        return None
    bm_map = benchmarks or load_benchmarks()
    row = dict(bm_map.get(str(lv), FALLBACK_BENCHMARKS.get(str(lv), FALLBACK_BENCHMARKS["1"])))
    claim = max(0, int(claim_consolation or 0))
    pred = max(0, int(predicted_consolation or 0))
    p25, p50, p75, p90 = row["p25"], row["p50"], row["p75"], row["p90"]

    if lv == 0:
        status = "property_only"
        comment = (
            "本案辨識為「無人傷／僅財損」案件。依民法第 195 條實務見解，單純車輛財物毀損通常不得請求精神慰撫金；"
            "若實際有受傷請於左側勾選或描述傷勢。"
        )
    elif claim <= 0:
        status = "no_claim"
        comment = (
            f"「{row['name']}」在資料庫 {row['count']} 筆核定判例中，實務常見區間（25%～75%）為 "
            f"${p25:,}～${p75:,} 元（中位數 ${p50:,} 元）。您尚未填寫請求慰撫金，系統依本案情節預估約 ${pred:,} 元。"
        )
    elif claim > p90:
        status = "very_high"
        comment = (
            f"您請求的慰撫金 ${claim:,} 元已高於 90% 同等級實務判決（P90 = ${p90:,} 元，常見區間 ${p25:,}～${p75:,} 元），"
            f"實務上遭法院大幅酌減的風險偏高（本案模型預估核定約 ${pred:,} 元）。"
        )
    elif claim > p75:
        status = "high"
        comment = (
            f"您請求的慰撫金 ${claim:,} 元略高於同等級實務常見區間上限（${p25:,}～${p75:,} 元，中位數 ${p50:,} 元），"
            f"建議備妥手術、復健或學經歷佐證，或評估法院酌減至約 ${pred:,} 元之可能。"
        )
    elif claim < p25:
        status = "low"
        comment = (
            f"您請求的慰撫金 ${claim:,} 元偏保守，低於同等級多數實務判例之常見區間（${p25:,}～${p75:,} 元），"
            f"在肇責明確情況下獲法院全數准許之機率較高。"
        )
    else:
        status = "normal"
        comment = (
            f"您請求的慰撫金 ${claim:,} 元正好落在同等級實務常見區間（${p25:,}～${p75:,} 元，中位數 ${p50:,} 元）內，"
            f"符合地方法院一般審酌行情。"
        )

    row.update({
        "predicted_consolation": pred,
        "claim_consolation": claim,
        "status": status,
        "comment": comment,
    })
    return row


def build_missing_hints(
    text: str,
    extracted: dict[str, Any],
    req_data: dict[str, Any],
) -> list[dict[str, Any]]:
    """偵測案情中缺漏但會顯著影響預測與折舊試算的關鍵資訊，產出可點擊跳轉的引導提示。"""
    hints: list[dict[str, Any]] = []
    t = (text or "").strip()
    lv = int(extracted.get("injury_level") or 0)
    claim_vehicle = int(extracted.get("claim_vehicle") or 0)
    claim_amount = int(extracted.get("claim_amount") or 0)
    claim_consol = int(extracted.get("claim_consolation") or 0)
    parts = int(req_data.get("claim_vehicle_parts") or 0)
    labor = int(req_data.get("claim_vehicle_labor") or 0)
    age = req_data.get("vehicle_age_years")
    ins_deduct = int(req_data.get("insurance_deduction") or 0)

    # 1. 案情文字過短
    if len(t) < 40:
        hints.append({
            "id": "short_text",
            "level": "info",
            "title": f"案情描述較簡短（目前僅 {len(t)} 字）",
            "detail": "建議補充雙方行向與違規（如左轉未禮讓、闖紅燈）、具體診斷傷名與各項支出金額，能讓相似判例檢索與模型預測更精準。",
            "target_id": "text",
            "expand_id": "",
            "action_label": "補充案情描述",
        })

    # 2. 有請求車損但缺車齡或零件/工資拆項
    if (claim_vehicle > 0 or any(k in t for k in ("修車", "車損", "維修費", "烤漆"))) and (parts <= 0 or age is None):
        amt_note = f"（${claim_vehicle:,} 元）" if claim_vehicle > 0 else ""
        hints.append({
            "id": "vehicle_depreciation",
            "level": "warn",
            "title": f"偵測到車輛修復請求{amt_note}，尚未進行零件折舊試算",
            "detail": "台灣法院實務對「更換新零件」會依車齡扣除折舊（汽車耐用 5 年、機車 3 年），「工資」則不折舊。補充車齡與零件／工資明細即可精算合理核准額。",
            "target_id": "vehicle_age_years",
            "expand_id": "adv-money",
            "action_label": "填寫車齡與零件折舊",
        })

    # 3. 中重度傷勢但未填學經歷、月薪或醫囑休養月數
    has_edu = bool(req_data.get("plaintiff_education") or extracted.get("plaintiff_education"))
    has_inc = bool(req_data.get("plaintiff_monthly_income") or extracted.get("plaintiff_monthly_income"))
    has_rest = bool(req_data.get("plaintiff_rest_months") or extracted.get("plaintiff_rest_months"))
    if lv >= 2 and not (has_edu and has_inc and has_rest):
        missing_parts = [
            lbl for ok, lbl in ((has_edu, "學歷"), (has_inc, "月收入"), (has_rest, "醫囑休養月數")) if not ok
        ]
        hints.append({
            "id": "plaintiff_background",
            "level": "info",
            "title": f"中重度傷勢建議補充：{'、'.join(missing_parts)}",
            "detail": "依最高法院 51 年台上字第 223 號判例，法院量定精神慰撫金會審酌兩造身分、學經歷與資力及休養期間；補充後有助提升慰撫金與分析精準度。",
            "target_id": "plaintiff_education",
            "expand_id": "adv-bg",
            "action_label": "補充背景與休養情形",
        })

    # 4. 受傷案件但未標示肇責佐證（刑事判決 / 車鑑會鑑定）
    if lv >= 1 and not extracted.get("has_criminal") and not extracted.get("has_appraisal"):
        hints.append({
            "id": "liability_evidence",
            "level": "info",
            "title": "尚未偵測到肇責佐證（刑事判決或車鑑會鑑定）",
            "detail": "在 12,174 筆真實判決模型中，「刑事過失傷害有罪判決」與「車鑑會／初判表肇事主因」是拉高勝訴率最關鍵的指標；若有相關文書建議勾選。",
            "target_id": "has_criminal",
            "expand_id": "",
            "action_label": "檢視肇責勾選項目",
        })

    # 5. 尚未填寫請求總額或精神慰撫金
    if claim_amount <= 0 or (lv >= 1 and claim_consol <= 0):
        hints.append({
            "id": "missing_amounts",
            "level": "warn",
            "title": "尚未完整填寫求償金額明細" if claim_amount <= 0 else "尚未填寫請求之「精神慰撫金」金額",
            "detail": "補充醫療費、工作損失、精神慰撫金等實際求償金額，才能正確計算判賠金額並比對實務行情落點。",
            "target_id": "claim_consolation" if claim_amount > 0 else "claim_amount",
            "expand_id": "",
            "action_label": "補充請求金額",
        })

    # 6. 受傷案件提醒已領強制險扣除
    if lv >= 1 and ins_deduct <= 0 and len(hints) < 4:
        hints.append({
            "id": "insurance_deduction",
            "level": "tip",
            "title": "若已領取強制險理賠，可填寫扣除額試算淨額",
            "detail": "依強制汽車責任保險法第 32 條，已領取之強制險理賠金會自總判賠金額中扣除；填入後系統會直接算出被告實付淨額。",
            "target_id": "insurance_deduction",
            "expand_id": "adv-money",
            "action_label": "填寫強制險扣除額",
        })

    return hints[:4]
