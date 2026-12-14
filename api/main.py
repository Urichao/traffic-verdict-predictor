"""智慧司法判決預測與可解釋案例分析系統 — FastAPI 後端。

整合：
1. 案件文字檔上傳解析（.txt / .docx / .pdf）與自動擷取預填（POST /api/upload-text）
2. 台灣民事法院標準「車輛修復零件折舊」試算（api.depreciation）
3. 判決要點規則擷取（parsing.extract_rules）
4. 訓練模型預測與 SHAP 可解釋分析 + 參考專案 HAN 句子注意力（model.predict）
5. 歷史相似判決檢索（retrieval.index）
6. 本地端 Gemma-4-E4B（Ollama / llama-server）RAG 法律分析生成（支援串流與同步模式）

啟動方式：
    uvicorn main:app --reload
"""
from __future__ import annotations

import hmac
import io
import json
import logging
import os
import sys
import time
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field, field_validator

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
import pandas as pd  # noqa: E402
from api.depreciation import calculate_depreciation, extract_vehicle_parts_labor  # noqa: E402
from api.insights import (  # noqa: E402
    build_consolation_benchmark_view,
    build_missing_hints,
    extract_court_key_excerpt,
    judicial_url_for_jid,
    load_benchmarks,
)
from llm.client import chat, stream_chat  # noqa: E402
from llm.prompts import ANALYZE_SYSTEM, build_rag_prompt  # noqa: E402
from model.predict import VerdictPredictor  # noqa: E402
from parsing.extract_rules import INJURY_LEVEL_NAMES, extract_features  # noqa: E402
from retrieval.index import CaseRetriever, format_case_id  # noqa: E402

app = FastAPI(title="台灣民事車禍判決預測與可解釋案例分析系統")
logger = logging.getLogger("traffic_verdict.api")
WEB_DIR = config.ROOT / "web"

MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_DOCX_XML_BYTES = 20 * 1024 * 1024
MAX_PDF_PAGES = 100
MAX_EXTRACTED_CHARS = 100_000
_ALLOWED_JS_ASSETS = frozenset({"engine"})
_ALLOWED_JSON_ASSETS = frozenset({"model_bundle", "cases_bundle"})
_LOCAL_HOSTS = frozenset({"127.0.0.1", "::1", "localhost", "testclient"})

_CSP_HEADER = (
    "default-src 'self'; "
    "script-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net; "
    "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
    "font-src 'self' https://fonts.gstatic.com data:; "
    "img-src 'self' data: blob:; "
    "connect-src 'self' https://generativelanguage.googleapis.com; "
    "object-src 'none'; "
    "base-uri 'self'; "
    "frame-ancestors 'none'"
)


@app.middleware("http")
async def add_security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "no-referrer")
    response.headers.setdefault("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
    response.headers.setdefault("Content-Security-Policy", _CSP_HEADER)
    return response

_predictor: VerdictPredictor | None = None
_retriever: CaseRetriever | None = None
_benchmarks: dict | None = None
_case_store: dict[str, dict[str, Any]] | None = None


def get_benchmarks() -> dict:
    global _benchmarks
    if _benchmarks is None:
        _benchmarks = load_benchmarks()
    return _benchmarks


def get_case_store() -> dict[str, dict[str, Any]]:
    """建立 JID → 判決詳情（主文、案情摘要、法院判斷重點）之快取索引供單案詳情查詢。"""
    global _case_store
    if _case_store is not None:
        return _case_store
    store: dict[str, dict[str, Any]] = {}
    if config.CASES_PATH.exists():
        cols = [
            "jid", "date", "title", "outcome", "claim_amount", "awarded_amount",
            "award_ratio", "plaintiff_fault", "awarded_consolation",
            "injury_level", "injury_terms", "main_text", "facts_text", "court_text",
        ]
        df = pd.read_parquet(config.CASES_PATH)
        avail = [c for c in cols if c in df.columns]
        for row in df[avail].to_dict("records"):
            jid = str(row.get("jid") or "")
            if jid:
                store[jid] = row
    _case_store = store
    return _case_store


def get_predictor() -> VerdictPredictor:
    global _predictor
    if _predictor is None:
        _predictor = VerdictPredictor()
    return _predictor


def get_retriever() -> CaseRetriever:
    global _retriever
    if _retriever is None:
        _retriever = CaseRetriever()
    return _retriever


class DepreciationRequest(BaseModel):
    vehicle_type: str = Field(default="car", max_length=32, description="car | motorcycle | commercial_car | truck")
    vehicle_age_years: float = Field(default=0.0, ge=0.0, le=50.0)
    parts_cost: int = Field(default=0, ge=0, le=1_000_000_000)
    labor_cost: int = Field(default=0, ge=0, le=1_000_000_000)
    method: str = Field(default="declining_balance", max_length=32, description="declining_balance | straight_line")


class PredictRequest(BaseModel):
    text: str = Field(..., max_length=20_000, description="使用者輸入的車禍案件事實描述")
    # 結構化傷勢與請求明細（可選填；未填時自動由 text 規則擷取）
    injury_level: int | None = Field(default=None, ge=0, le=4, description="0=無傷,1=輕傷,2=骨折中傷,3=重傷,4=死亡")
    injury_terms: list[str] | str | None = None
    hospital_days: int | None = Field(default=None, ge=0, le=3650)
    surgery: bool | None = None
    disability: bool | None = None
    has_criminal: bool | None = None
    has_appraisal: bool | None = None
    claims_contributory: bool | None = None
    v_red_light: bool | None = None
    v_drunk: bool | None = None
    v_speeding: bool | None = None
    v_no_yield: bool | None = None
    # 基本與擴充請求金額欄位
    claim_medical: int | None = Field(default=None, ge=0, le=1_000_000_000)
    claim_future_medical: int | None = Field(default=None, ge=0, le=1_000_000_000)
    claim_care: int | None = Field(default=None, ge=0, le=1_000_000_000)
    claim_transport: int | None = Field(default=None, ge=0, le=1_000_000_000)
    claim_work_loss: int | None = Field(default=None, ge=0, le=1_000_000_000)
    claim_labor_loss: int | None = Field(default=None, ge=0, le=1_000_000_000)
    claim_vehicle: int | None = Field(default=None, ge=0, le=1_000_000_000)
    claim_funeral: int | None = Field(default=None, ge=0, le=1_000_000_000)
    claim_support: int | None = Field(default=None, ge=0, le=1_000_000_000)
    claim_consolation: int | None = Field(default=None, ge=0, le=1_000_000_000)
    claim_amount: int | None = Field(default=None, ge=0, le=1_000_000_000)
    insurance_deduction: int | None = Field(default=None, ge=0, le=1_000_000_000, description="已領強制險／任意險理賠扣除額")
    # 車輛修復折舊試算欄位
    vehicle_type: str | None = Field(default=None, max_length=32, description="car | motorcycle | commercial_car | truck")
    vehicle_age_years: float | None = Field(default=None, ge=0.0, le=50.0)
    depreciation_method: str | None = Field(default="declining_balance", max_length=32)
    claim_vehicle_parts: int | None = Field(default=None, ge=0, le=1_000_000_000)
    claim_vehicle_labor: int | None = Field(default=None, ge=0, le=1_000_000_000)
    # 當事人學經歷與休養情形（對齊 parsing/extract_rules.py 新欄位）
    plaintiff_education: str | None = Field(default=None, max_length=64)
    plaintiff_occupation: str | None = Field(default=None, max_length=64)
    plaintiff_monthly_income: int | None = Field(default=None, ge=0, le=100_000_000)
    plaintiff_rest_months: float | None = Field(default=None, ge=0.0, le=240.0)
    plaintiff_labor_loss_ratio: float | None = Field(default=None, ge=0.0, le=1.0)
    sync_llm: bool = Field(default=False, description="是否於 /api/predict 同步等待 Gemma 生成（預設前端改用串流端點）")

    @field_validator("injury_terms")
    @classmethod
    def _cap_injury_terms(cls, v):
        if v is None:
            return v
        if isinstance(v, str):
            return v[:300]
        if isinstance(v, list):
            return [str(item)[:60] for item in v[:30]]
        return v


class Factor(BaseModel):
    feature: str = ""
    name: str = ""
    term: str
    effect: int
    weight: float


class SentenceWeight(BaseModel):
    sentence: str
    score: float


class SimilarCase(BaseModel):
    jid: str = ""
    case_id: str
    judicial_url: str = ""
    similarity: float
    verdict: str
    claim_amount: int = 0
    awarded_amount: int = 0
    awarded_consolation: int = 0
    plaintiff_fault: float = 0.0
    summary: str
    main_excerpt: str = ""
    court_excerpt: str = ""


class PredictResponse(BaseModel):
    label: str
    confidence: float
    class_probs: dict[str, float]
    predicted_ratio: float
    predicted_award: int
    predicted_fault: float
    predicted_consolation: int
    extracted: dict
    depreciation: dict | None = None
    consolation_benchmark: dict | None = None
    missing_hints: list[dict] = Field(default_factory=list)
    insurance_deduction: int = 0
    net_award_after_insurance: int = 0
    reason: str
    factors: list[Factor]
    sentence_scores: list[SentenceWeight]
    similar: list[SimilarCase]
    decision_trace: dict | None = None
    metrics: dict
    elapsed_ms: int
    source: str
    llm_model: str
    error: str | None = None


def _decode_text_bytes(raw: bytes) -> str:
    for enc in ("utf-8-sig", "utf-8", "cp950", "big5", "utf-16"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def _extract_docx_bytes(raw: bytes) -> str:
    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        try:
            info = zf.getinfo("word/document.xml")
        except KeyError as exc:
            raise ValueError("缺少 word/document.xml") from exc
        if info.file_size > MAX_DOCX_XML_BYTES:
            raise ValueError("文件解壓縮後內容過大，已拒絕解析。")
        with zf.open(info, "r") as stream:
            xml_bytes = stream.read(MAX_DOCX_XML_BYTES + 1)
        if len(xml_bytes) > MAX_DOCX_XML_BYTES:
            raise ValueError("文件解壓縮後內容過大，已拒絕解析。")
    upper_head = xml_bytes[:4096].upper()
    if b"<!DOCTYPE" in upper_head or b"<!ENTITY" in upper_head:
        raise ValueError("偵測到不安全的 XML 實體宣告，已拒絕解析。")
    root = ET.fromstring(xml_bytes)
    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    paras = []
    total_chars = 0
    for p in root.findall(".//w:p", ns):
        texts = [t.text for t in p.findall(".//w:t", ns) if t.text]
        line = "".join(texts).strip()
        if line:
            paras.append(line)
            total_chars += len(line)
            if total_chars >= MAX_EXTRACTED_CHARS:
                break
    return "\n".join(paras)[:MAX_EXTRACTED_CHARS]


def _extract_pdf_bytes(raw: bytes) -> str:
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise HTTPException(status_code=400, detail="伺服器尚未安裝 pypdf，暫時無法解析 PDF 檔。") from exc
    reader = PdfReader(io.BytesIO(raw))
    pages = []
    total_chars = 0
    for page in reader.pages[:MAX_PDF_PAGES]:
        txt = (page.extract_text() or "").strip()
        if txt:
            pages.append(txt)
            total_chars += len(txt)
            if total_chars >= MAX_EXTRACTED_CHARS:
                break
    return "\n".join(pages)[:MAX_EXTRACTED_CHARS]


def _overrides_from_req(req: PredictRequest) -> dict[str, Any]:
    keys = (
        "injury_level", "injury_terms", "hospital_days", "surgery", "disability",
        "has_criminal", "has_appraisal", "claims_contributory",
        "v_red_light", "v_drunk", "v_speeding", "v_no_yield",
        "claim_medical", "claim_future_medical", "claim_care", "claim_transport",
        "claim_work_loss", "claim_labor_loss", "claim_vehicle",
        "claim_funeral", "claim_support", "claim_consolation", "claim_amount",
        "insurance_deduction", "vehicle_type", "vehicle_age_years", "depreciation_method",
        "claim_vehicle_parts", "claim_vehicle_labor", "plaintiff_education",
        "plaintiff_occupation", "plaintiff_monthly_income", "plaintiff_rest_months",
        "plaintiff_labor_loss_ratio",
    )
    ov: dict[str, Any] = {k: getattr(req, k) for k in keys if getattr(req, k) is not None}
    return ov


def _compute_depreciation_for_req(req: PredictRequest) -> dict[str, Any] | None:
    parts = int(req.claim_vehicle_parts or 0)
    labor = int(req.claim_vehicle_labor or 0)
    if parts <= 0 and labor <= 0:
        return None
    return calculate_depreciation(
        vehicle_type=req.vehicle_type or "car",
        vehicle_age_years=float(req.vehicle_age_years or 0.0),
        parts_cost=parts,
        labor_cost=labor,
        method=req.depreciation_method or "declining_balance",
    )


def _build_enriched_prompt(
    req: PredictRequest,
    pred: dict[str, Any],
    sim_list: list[dict[str, Any]],
    depreciation: dict[str, Any] | None,
) -> str:
    st = dict(pred["structured"])
    if depreciation and depreciation.get("applied"):
        st["depreciation_result"] = (
            f"{depreciation['formula_note']}"
            f"原請求修車 {depreciation['original_total']:,} 元（零件 {depreciation['parts_original']:,}＋工資 {depreciation['labor_original']:,}），"
            f"折舊後預估核准 {depreciation['approved_total']:,} 元（扣除折舊 {depreciation['deducted_amount']:,} 元）。"
        )
    if req.plaintiff_education:
        st["plaintiff_education"] = req.plaintiff_education
    if req.plaintiff_occupation:
        st["plaintiff_occupation"] = req.plaintiff_occupation
    if req.plaintiff_monthly_income is not None:
        st["plaintiff_monthly_income"] = req.plaintiff_monthly_income

    base = build_rag_prompt(req.text, st, pred, pred["factors"], sim_list)
    extra_lines: list[str] = []
    if (req.insurance_deduction or 0) > 0:
        extra_lines.append(f"【保險理賠扣除】已領強制險／保險理賠 {int(req.insurance_deduction):,} 元（依法應自總判賠金額中扣除）。")
    rest = req.plaintiff_rest_months if req.plaintiff_rest_months is not None else st.get("plaintiff_rest_months")
    if rest:
        extra_lines.append(f"【醫囑休養期間】{rest} 個月。")

    if not extra_lines:
        return base
    return base + "\n" + "\n".join(extra_lines)


def _rule_summary(ml: dict, depreciation: dict | None = None, ins_deduct: int = 0) -> str:
    st = ml["structured"]
    dep_txt = ""
    if depreciation and depreciation.get("applied"):
        dep_txt = (
            f"另依{depreciation['method_name']}試算車輛零件折舊，修車費由 {depreciation['original_total']:,} 元"
            f"核減為 {depreciation['approved_total']:,} 元（扣除折舊 {depreciation['deducted_amount']:,} 元）。"
        )
    ins_txt = ""
    if ins_deduct > 0:
        net = max(0, int(ml["predicted_award"]) - ins_deduct)
        ins_txt = f"若再扣除已領強制險／保險理賠 {ins_deduct:,} 元，被告實際尚須給付淨額約 {net:,} 元。"
    return (
        f"依訓練模型（LightGBM）比照過去民事車禍判決分析：本案傷勢屬於「{st.get('injury_level_name')}」，"
        f"原告請求總額 {int(st.get('claim_amount') or 0):,} 元。"
        f"模型預測判決結果為「{ml['label']}」（信心度 {ml['confidence']:.0%}），"
        f"預估原告與有過失比例約 {ml['predicted_fault']:.0%}，"
        f"預估法院核定精神慰撫金約 {ml['predicted_consolation']:,} 元，"
        f"預估總判賠金額約新臺幣 {ml['predicted_award']:,} 元（占請求金額 {ml['predicted_ratio']:.0%}）。"
        f"{dep_txt}{ins_txt}"
    )


class ExtractRequest(BaseModel):
    text: str = Field(default="", max_length=20_000, description="使用者輸入之案情文字")


def _extract_form_fields(text: str) -> dict[str, Any]:
    """從案情文字自動擷取所有表單欄位（供 /api/extract 與 /api/upload-text 共用）。"""
    feats = extract_features(text)
    veh_parts = extract_vehicle_parts_labor(text)
    t = text or ""
    injury_level = int(feats.get("injury_level") or 0)
    explicit_no_injury = (
        injury_level == 0
        and (
            any(k in t for k in ("無人受傷", "沒有受傷", "未受傷", "並未受傷", "僅車損", "單純車損", "純財損"))
            or int(feats.get("claim_vehicle") or 0) > 0
            or bool(veh_parts.get("claim_vehicle_parts"))
            or bool(veh_parts.get("claim_vehicle_labor"))
        )
    )
    has_neg_surgery = any(k in t for k in ("沒有手術", "未手術", "無須手術", "無需手術", "沒有開刀", "未開刀", "不用開刀"))
    surgery_val = bool(feats.get("surgery"))
    surgery_explicit = True if surgery_val else (False if has_neg_surgery else None)

    chip_map = (
        ("擦挫傷", ("擦挫傷", "挫傷", "擦傷", "瘀傷", "挫擦傷", "瘀青", "黑青", "破皮", "扭傷", "拉傷")),
        ("骨折", ("骨折", "骨裂", "粉碎性", "肋骨", "打鋼釘")),
        ("腦震盪", ("腦震盪",)),
        ("韌帶撕裂", ("韌帶撕裂", "韌帶斷裂", "半月板", "肌袖撕裂")),
        ("顱內出血", ("顱內出血", "腦出血", "硬腦膜", "蜘蛛網膜下腔出血", "腦挫傷")),
        ("勞動能力減損", ("勞動能力減損", "減少勞動能力", "失能")),
    )
    injury_chips = [name for name, kws in chip_map if any(k in t for k in kws)]

    claim_vehicle = int(feats.get("claim_vehicle") or 0)
    parts_v = int(veh_parts.get("claim_vehicle_parts") or 0)
    labor_v = int(veh_parts.get("claim_vehicle_labor") or 0)
    if claim_vehicle == 0 and (parts_v > 0 or labor_v > 0):
        claim_vehicle = parts_v + labor_v

    claim_amount = int(feats.get("claim_amount") or 0)
    item_sum = (
        int(feats.get("claim_medical") or 0)
        + int(feats.get("claim_future_medical") or 0)
        + int(feats.get("claim_care") or 0)
        + int(feats.get("claim_transport") or 0)
        + int(feats.get("claim_work_loss") or 0)
        + int(feats.get("claim_labor_loss") or 0)
        + claim_vehicle
        + int(feats.get("claim_funeral") or 0)
        + int(feats.get("claim_support") or 0)
        + int(feats.get("claim_consolation") or 0)
    )
    if item_sum > claim_amount:
        claim_amount = item_sum

    return {
        "injury_level": injury_level,
        "injury_level_name": INJURY_LEVEL_NAMES.get(injury_level, ""),
        "explicit_no_injury": explicit_no_injury,
        "injury_terms": feats.get("injury_terms", []),
        "injury_chips": injury_chips,
        "hospital_days": int(feats.get("hospital_days") or 0),
        "surgery": surgery_val,
        "surgery_explicit": surgery_explicit,
        "disability": bool(feats.get("disability")),
        "has_criminal": bool(feats.get("has_criminal")),
        "has_appraisal": bool(feats.get("has_appraisal")),
        "claims_contributory": bool(feats.get("claims_contributory")),
        "v_red_light": bool(feats.get("v_red_light")),
        "v_drunk": bool(feats.get("v_drunk")),
        "v_no_yield": bool(feats.get("v_no_yield")),
        "claim_medical": int(feats.get("claim_medical") or 0),
        "claim_future_medical": int(feats.get("claim_future_medical") or 0),
        "claim_care": int(feats.get("claim_care") or 0),
        "claim_transport": int(feats.get("claim_transport") or 0),
        "claim_work_loss": int(feats.get("claim_work_loss") or 0),
        "claim_labor_loss": int(feats.get("claim_labor_loss") or 0),
        "claim_vehicle": claim_vehicle,
        "claim_funeral": int(feats.get("claim_funeral") or 0),
        "claim_support": int(feats.get("claim_support") or 0),
        "claim_consolation": int(feats.get("claim_consolation") or 0),
        "claim_amount": claim_amount,
        "claim_vehicle_parts": veh_parts["claim_vehicle_parts"],
        "claim_vehicle_labor": veh_parts["claim_vehicle_labor"],
        "vehicle_age_years": veh_parts["vehicle_age_years"],
        "vehicle_type": veh_parts["vehicle_type"],
        "insurance_deduction": veh_parts["insurance_deduction"],
        "plaintiff_education": feats.get("plaintiff_education"),
        "plaintiff_occupation": feats.get("plaintiff_occupation"),
        "plaintiff_monthly_income": feats.get("plaintiff_monthly_income"),
        "plaintiff_rest_months": feats.get("plaintiff_rest_months"),
        "plaintiff_labor_loss_ratio": feats.get("plaintiff_labor_loss_ratio"),
    }


@app.post("/api/extract")
def extract_from_text(req: ExtractRequest):
    """即時從使用者輸入的案情文字中自動擷取傷勢、違規、各項金額、折舊與背景欄位。"""
    text = (req.text or "").strip()
    if not text:
        return {"extracted": {}}
    return {"extracted": _extract_form_fields(text)}


@app.post("/api/upload-text")
async def upload_text(file: UploadFile = File(...)):
    """上傳案情文字檔（.txt / .docx / .pdf / .md），回傳純文字與自動擷取之結構化欄位供前端預填。"""
    raw_name = file.filename or "case.txt"
    safe_name = Path(raw_name.replace("\\", "/")).name[:120] or "case.txt"
    suffix = Path(safe_name).suffix.lower()
    chunks = bytearray()
    while True:
        chunk = await file.read(65536)
        if not chunk:
            break
        chunks.extend(chunk)
        if len(chunks) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="檔案過大，請上傳 10 MB 以下之文字或文件檔。")
    raw = bytes(chunks)

    if suffix in (".txt", ".md", ".csv", ""):
        text = _decode_text_bytes(raw)[:MAX_EXTRACTED_CHARS]
    elif suffix == ".docx":
        try:
            text = _extract_docx_bytes(raw)
        except Exception as exc:
            logger.warning("DOCX 解析失敗 (%s): %s", safe_name, type(exc).__name__)
            raise HTTPException(status_code=400, detail="Word (.docx) 檔案格式異常或無法解析，請確認檔案未損毀。") from exc
    elif suffix == ".pdf":
        try:
            text = _extract_pdf_bytes(raw)
        except HTTPException:
            raise
        except Exception as exc:
            logger.warning("PDF 解析失敗 (%s): %s", safe_name, type(exc).__name__)
            raise HTTPException(status_code=400, detail="PDF 檔案格式異常或無法解析，請確認檔案未加密或損毀。") from exc
    else:
        raise HTTPException(status_code=400, detail="不支援的檔案格式，請上傳 .txt、.docx 或 .pdf。")

    text = text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="檔案中未讀取到任何文字內容。")

    return {"filename": safe_name, "text": text, "extracted": _extract_form_fields(text)}


@app.post("/api/depreciation")
def depreciation_preview(req: DepreciationRequest):
    """即時試算車輛修復零件折舊（汽車 5 年、機車 3 年，工資不折舊）。"""
    return calculate_depreciation(
        vehicle_type=req.vehicle_type,
        vehicle_age_years=req.vehicle_age_years,
        parts_cost=req.parts_cost,
        labor_cost=req.labor_cost,
        method=req.method,
    )


@app.post("/api/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    t0 = time.perf_counter()
    overrides = _overrides_from_req(req)
    depreciation = _compute_depreciation_for_req(req)
    pred = get_predictor().predict_one(req.text, overrides)
    sim_list = get_retriever().search(req.text, overrides, top_k=5)

    ins_deduct = int(req.insurance_deduction or 0)
    net_award = max(0, int(pred["predicted_award"]) - ins_deduct)
    reason = _rule_summary(pred, depreciation, ins_deduct)
    source = "ml"
    error = None

    if req.sync_llm:
        prompt = _build_enriched_prompt(req, pred, sim_list, depreciation)
        try:
            reason = chat(
                [{"role": "system", "content": ANALYZE_SYSTEM}, {"role": "user", "content": prompt}],
                temperature=0.2,
                max_tokens=420,
            )
            source = "ml+llm"
        except Exception as e:
            logger.warning("同步呼叫語言模型失敗: %s", type(e).__name__)
            error = "語言模型暫時無法連線，已顯示訓練模型結構化分析結果。"

    st = pred["structured"]
    extracted_view = {
        "injury_level": st.get("injury_level", 0),
        "injury_level_name": st.get("injury_level_name", ""),
        "injury_terms": st.get("injury_terms", []),
        "hospital_days": st.get("hospital_days", 0),
        "surgery": bool(st.get("surgery")),
        "disability": bool(st.get("disability")),
        "has_criminal": bool(st.get("has_criminal")),
        "has_appraisal": bool(st.get("has_appraisal")),
        "claims_contributory": bool(st.get("claims_contributory")),
        "v_red_light": bool(st.get("v_red_light")),
        "v_drunk": bool(st.get("v_drunk")),
        "v_no_yield": bool(st.get("v_no_yield")),
        "v_speeding": bool(st.get("v_speeding")),
        "defendant_absent": bool(st.get("defendant_absent")),
        "settled_or_no_fault": bool(st.get("settled_or_no_fault")),
        "veh_motorcycle": bool(st.get("veh_motorcycle")),
        "veh_car": bool(st.get("veh_car")),
        "veh_truck": bool(st.get("veh_truck")),
        "pedestrian": bool(st.get("pedestrian")),
        "claim_amount": int(st.get("claim_amount") or 0),
        "claim_medical": int(st.get("claim_medical") or 0),
        "claim_future_medical": int(st.get("claim_future_medical") or 0),
        "claim_care": int(st.get("claim_care") or 0),
        "claim_transport": int(st.get("claim_transport") or 0),
        "claim_work_loss": int(st.get("claim_work_loss") or 0),
        "claim_labor_loss": int(st.get("claim_labor_loss") or 0),
        "claim_vehicle": int(st.get("claim_vehicle") or 0),
        "claim_funeral": int(st.get("claim_funeral") or 0),
        "claim_support": int(st.get("claim_support") or 0),
        "claim_consolation": int(st.get("claim_consolation") or 0),
        "plaintiff_education": req.plaintiff_education or st.get("plaintiff_education"),
        "plaintiff_occupation": req.plaintiff_occupation or st.get("plaintiff_occupation"),
        "plaintiff_monthly_income": (
            req.plaintiff_monthly_income
            if req.plaintiff_monthly_income is not None
            else st.get("plaintiff_monthly_income")
        ),
        "plaintiff_rest_months": (
            req.plaintiff_rest_months
            if req.plaintiff_rest_months is not None
            else st.get("plaintiff_rest_months")
        ),
        "plaintiff_labor_loss_ratio": (
            req.plaintiff_labor_loss_ratio
            if req.plaintiff_labor_loss_ratio is not None
            else st.get("plaintiff_labor_loss_ratio")
        ),
    }

    benchmark_view = build_consolation_benchmark_view(
        injury_level=int(extracted_view["injury_level"]),
        predicted_consolation=int(pred["predicted_consolation"]),
        claim_consolation=int(extracted_view["claim_consolation"]),
        benchmarks=get_benchmarks(),
    )
    missing_hints = build_missing_hints(req.text, extracted_view, req.model_dump())

    ms = int((time.perf_counter() - t0) * 1000)
    return PredictResponse(
        label=pred["label"],
        confidence=pred["confidence"],
        class_probs=pred["class_probs"],
        predicted_ratio=pred["predicted_ratio"],
        predicted_award=pred["predicted_award"],
        predicted_fault=pred["predicted_fault"],
        predicted_consolation=pred["predicted_consolation"],
        extracted=extracted_view,
        depreciation=depreciation,
        consolation_benchmark=benchmark_view,
        missing_hints=missing_hints,
        insurance_deduction=ins_deduct,
        net_award_after_insurance=net_award,
        reason=reason,
        factors=[Factor(**f) for f in pred["factors"]],
        sentence_scores=[SentenceWeight(sentence=s["sentence"], score=s["score"]) for s in pred["sentence_scores"]],
        similar=[SimilarCase(**c) for c in sim_list],
        decision_trace=pred.get("decision_trace"),
        metrics=pred["metrics"],
        elapsed_ms=ms,
        source=source,
        llm_model=config.LLM_MODEL,
        error=error,
    )


@app.post("/api/explain/stream")
def explain_stream(req: PredictRequest):
    """SSE 串流端點：將訓練模型預測結果與相似判決餵給 Gemma-4-E4B，即時串流生成白話法律分析。"""
    overrides = _overrides_from_req(req)
    depreciation = _compute_depreciation_for_req(req)
    pred = get_predictor().predict_one(req.text, overrides)
    sim_list = get_retriever().search(req.text, overrides, top_k=4)
    prompt = _build_enriched_prompt(req, pred, sim_list, depreciation)
    messages = [
        {"role": "system", "content": ANALYZE_SYSTEM},
        {"role": "user", "content": prompt},
    ]

    def event_gen():
        try:
            for piece in stream_chat(messages, temperature=0.2, max_tokens=420):
                yield f"data: {json.dumps({'delta': piece}, ensure_ascii=False)}\n\n"
            yield "data: [DONE]\n\n"
        except Exception as e:
            logger.warning("串流呼叫語言模型失敗: %s", type(e).__name__)
            err_msg = f"語言模型（{config.LLM_MODEL}）目前無法連線，已顯示結構化分析摘要。"
            yield f"data: {json.dumps({'error': err_msg}, ensure_ascii=False)}\n\n"
            yield "data: [DONE]\n\n"

    return StreamingResponse(event_gen(), media_type="text/event-stream")


@app.get("/api/case/{jid:path}")
def get_case_detail(jid: str):
    """查詢單筆歷史真實判決之主文原文、案情事實摘要、法院判斷重點與司法院直達連結。"""
    if not jid or len(jid) > 120 or any(ord(ch) < 32 for ch in jid):
        raise HTTPException(status_code=400, detail="無效的案件識別碼格式")
    row = get_case_store().get(jid)
    if row is None:
        # 若環境無完整 cases.parquet，退回從檢索索引查詢精簡欄位
        r_cases = get_retriever().cases
        matched = r_cases[r_cases["jid"] == jid]
        if matched.empty:
            raise HTTPException(status_code=404, detail="查無此案號之歷史判決資料")
        row = matched.iloc[0].to_dict()

    lv = int(row.get("injury_level") or 0)
    fault = row.get("plaintiff_fault")
    consol = row.get("awarded_consolation")
    main_text = str(row.get("main_text") or "").strip()
    facts_text = str(row.get("facts_text") or "").strip()
    court_text = str(row.get("court_text") or row.get("court_excerpt") or "").strip()

    return {
        "jid": jid,
        "case_id": format_case_id(row),
        "date": str(row.get("date") or ""),
        "title": str(row.get("title") or "損害賠償(交通)"),
        "verdict": str(row.get("outcome") or ""),
        "injury_level": lv,
        "injury_level_name": INJURY_LEVEL_NAMES.get(lv, ""),
        "injury_terms": str(row.get("injury_terms") or ""),
        "claim_amount": int(row.get("claim_amount") or 0),
        "awarded_amount": int(row.get("awarded_amount") or 0),
        "plaintiff_fault": float(fault) if pd.notna(fault) else 0.0,
        "awarded_consolation": int(consol) if pd.notna(consol) and float(consol) > 0 else 0,
        "main_text": main_text or "（本案索引未收錄完整主文，請點擊下方按鈕前往司法院系統查閱原文）",
        "facts_excerpt": (facts_text[:900] + "…") if len(facts_text) > 900 else facts_text,
        "court_excerpt": extract_court_key_excerpt(court_text, max_len=900) if court_text else "",
        "judicial_url": judicial_url_for_jid(jid),
    }


@app.post("/api/reload")
def reload_models(request: Request):
    """熱更新：僅限本機或持有管理金鑰（ADMIN_RELOAD_TOKEN）之請求觸發。"""
    admin_token = os.getenv("ADMIN_RELOAD_TOKEN", "").strip()
    client_host = request.client.host if request.client else ""
    if admin_token:
        supplied = request.headers.get("X-Admin-Token", "").strip()
        if not supplied or not hmac.compare_digest(supplied, admin_token):
            raise HTTPException(status_code=403, detail="未經授權的熱更新請求")
    elif client_host not in _LOCAL_HOSTS:
        raise HTTPException(status_code=403, detail="熱更新端點僅限本機管理存取")

    global _predictor, _retriever, _benchmarks, _case_store
    _predictor = VerdictPredictor()
    _retriever = CaseRetriever()
    _benchmarks = load_benchmarks()
    _case_store = None
    return {
        "reloaded": True,
        "indexed_cases": len(_retriever.cases),
        "metrics": _predictor.metrics,
    }


@app.get("/api/status")
def status():
    p = get_predictor()
    r = get_retriever()
    parsed = urlparse(config.LLM_URL or "")
    llm_mode = "local" if (parsed.hostname in _LOCAL_HOSTS) else "remote"
    return {
        "model_ready": True,
        "indexed_cases": len(r.cases),
        "metrics": p.metrics,
        "llm_configured": bool(config.LLM_URL),
        "llm_mode": llm_mode,
        "llm_model": config.LLM_MODEL,
    }


@app.get("/")
def index():
    return FileResponse(WEB_DIR / "index.html")


def _safe_web_asset(name: str, ext: str, allowed: frozenset[str]) -> Path:
    if name not in allowed:
        raise HTTPException(status_code=404, detail="找不到請求的靜態資源")
    target = (WEB_DIR / f"{name}.{ext}").resolve()
    web_root = WEB_DIR.resolve()
    if not target.is_relative_to(web_root) or not target.is_file():
        raise HTTPException(status_code=404, detail="找不到請求的靜態資源")
    return target


@app.get("/{asset_name}.js")
def serve_js(asset_name: str):
    return FileResponse(_safe_web_asset(asset_name, "js", _ALLOWED_JS_ASSETS), media_type="application/javascript")


@app.get("/{asset_name}.json")
def serve_json(asset_name: str):
    return FileResponse(_safe_web_asset(asset_name, "json", _ALLOWED_JSON_ASSETS), media_type="application/json")
