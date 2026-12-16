"""全端與 API 新功能測試：車輛零件折舊試算、文字檔上傳 (.txt/.docx)、擴充欄位與推論效能。"""
from __future__ import annotations

import io
import sys
import zipfile
from pathlib import Path

from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from api.depreciation import calculate_depreciation, extract_vehicle_parts_labor  # noqa: E402
from api.main import app  # noqa: E402

client = TestClient(app)


def test_depreciation_car_and_motorcycle():
    # 自用小客車（耐用 5 年，定率遞減率 0.369），滿 1 年零件 100,000 → 63,100，工資 20,000 不折舊
    d1 = calculate_depreciation(vehicle_type="car", vehicle_age_years=1.0, parts_cost=100000, labor_cost=20000)
    assert d1["applied"] is True
    assert d1["parts_depreciated"] == 63100
    assert d1["approved_total"] == 83100
    assert d1["deducted_amount"] == 36900

    # 超過耐用年數（機車 3 年，車齡 5 年）→ 殘值下限 10%
    d2 = calculate_depreciation(vehicle_type="motorcycle", vehicle_age_years=5.0, parts_cost=30000, labor_cost=5000)
    assert d2["residual_ratio"] == 0.1
    assert d2["parts_depreciated"] == 3000
    assert d2["approved_total"] == 8000

    # 平均法（自用小客車 5 年，殘值下限 1/6，車齡 5 年）
    d3 = calculate_depreciation(
        vehicle_type="car", vehicle_age_years=5.0, parts_cost=60000, labor_cost=10000, method="straight_line"
    )
    assert d3["parts_depreciated"] == 10000
    assert d3["approved_total"] == 20000


def test_extract_vehicle_parts_labor():
    info = extract_vehicle_parts_labor("我騎機車車齡3年，修車零件費18,000元、工資6,000元。")
    assert info["claim_vehicle_parts"] == 18000
    assert info["claim_vehicle_labor"] == 6000
    assert info["vehicle_age_years"] == 3.0
    assert info["vehicle_type"] == "motorcycle"


def test_upload_txt_and_docx_api():
    txt_content = (
        "我大學畢業，從事工程師工作，每月收入約5萬元。"
        "我騎機車遭汽車未禮讓撞擊致右鎖骨骨折，住院4日並開刀，醫囑休養約2個月。"
        "支出醫療費用35,000元、計程車資3,000元、請假扣薪40,000元、修車零件12,000元、工資4,000元，車齡2年。"
    )
    r_txt = client.post(
        "/api/upload-text",
        files={"file": ("case_oral.txt", txt_content.encode("utf-8"), "text/plain")},
    )
    assert r_txt.status_code == 200, r_txt.text
    ex = r_txt.json()["extracted"]
    assert ex["injury_level"] == 2
    assert ex["hospital_days"] == 4
    assert ex["surgery"] is True
    assert ex["claim_medical"] == 35000
    assert ex["claim_transport"] == 3000
    assert ex["claim_work_loss"] == 40000
    assert ex["claim_vehicle_parts"] == 12000
    assert ex["claim_vehicle_labor"] == 4000
    assert ex["plaintiff_education"] == "大學"
    assert ex["plaintiff_occupation"] == "工程師"
    assert ex["plaintiff_monthly_income"] == 50000
    assert ex["plaintiff_rest_months"] == 2

    # 測試 .docx 壓縮 XML 解析
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr(
            "word/document.xml",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
            '<w:body><w:p><w:r><w:t>我高中畢業，月收入約35,000元，計程車資2,000元。</w:t></w:r></w:p></w:body>'
            "</w:document>",
        )
    r_docx = client.post(
        "/api/upload-text",
        files={"file": ("draft.docx", buf.getvalue(), "application/vnd.openxmlformats-officedocument.wordprocessingml.document")},
    )
    assert r_docx.status_code == 200, r_docx.text
    assert r_docx.json()["extracted"]["plaintiff_monthly_income"] == 35000
    assert r_docx.json()["extracted"]["claim_transport"] == 2000


def test_predict_with_depreciation_and_extra_fields():
    payload = {
        "text": "被告開車左轉未禮讓直行機車，致原告受有左橈骨骨折，住院5日並接受手術，請求醫療費45,000元、精神慰撫金200,000元。",
        "injury_level": 2,
        "hospital_days": 5,
        "surgery": True,
        "vehicle_type": "motorcycle",
        "vehicle_age_years": 2.0,
        "claim_vehicle_parts": 20000,
        "claim_vehicle_labor": 5000,
        "claim_future_medical": 15000,
        "claim_transport": 3000,
        "insurance_deduction": 30000,
        "plaintiff_education": "大學",
        "plaintiff_occupation": "工程師",
        "plaintiff_monthly_income": 55000,
        "plaintiff_rest_months": 3.0,
    }
    # 預先熱機載入模型與 3.3 萬筆判例索引，避免首次冷啟動反序列化 I/O 干擾推論耗時斷言
    warmup = client.post("/api/predict", json=payload)
    assert warmup.status_code == 200, warmup.text

    r = client.post("/api/predict", json=payload)
    assert r.status_code == 200, r.text
    data = r.json()
    assert data["elapsed_ms"] < 3000
    assert data["depreciation"]["applied"] is True
    assert data["depreciation"]["original_total"] == 25000
    assert data["depreciation"]["approved_total"] < 25000
    assert data["insurance_deduction"] == 30000
    assert data["net_award_after_insurance"] == max(0, data["predicted_award"] - 30000)
    assert data["extracted"]["claim_future_medical"] == 15000
    assert data["extracted"]["claim_transport"] == 3000
    assert data["extracted"]["plaintiff_monthly_income"] == 55000
    # 驗證 Item 5：精神慰撫金行情分位數
    bm = data["consolation_benchmark"]
    assert bm is not None
    assert bm["p25"] <= bm["p50"] <= bm["p75"] <= bm["p90"]
    assert bm["status"] == "normal"  # 骨折請求 20 萬落在 8萬~25萬 常見區間
    # 驗證 Item 6：相似判例附 jid 與司法院連結，且可透過 /api/case/{jid} 查詢主文原文
    assert len(data["similar"]) > 0
    first_sim = data["similar"][0]
    assert first_sim["jid"]
    assert "judgment.judicial.gov.tw/FJUD/data.aspx?ty=JD&id=" in first_sim["judicial_url"]
    r_case = client.get(f"/api/case/{first_sim['jid']}")
    assert r_case.status_code == 200, r_case.text
    detail = r_case.json()
    assert detail["jid"] == first_sim["jid"]
    assert detail["main_text"]


def test_smart_missing_hints_and_high_consolation_warning():
    # 短描述 + 有修車費但沒填車齡/零件 + 骨折開價 100 萬慰撫金
    r = client.post("/api/predict", json={
        "text": "騎車被撞鎖骨骨折，修車費40,000元，精神慰撫金1,000,000元。",
    })
    assert r.status_code == 200, r.text
    data = r.json()
    assert data["consolation_benchmark"]["status"] == "very_high"
    hint_ids = {h["id"] for h in data["missing_hints"]}
    assert "short_text" in hint_ids
    assert "vehicle_depreciation" in hint_ids
    assert "plaintiff_background" in hint_ids
    assert "liability_evidence" in hint_ids


def test_live_extract_endpoint_formal_and_property_only():
    formal_text = (
        "被告無照駕駛自用小客車左轉未禮讓直行車，撞擊原告普通重型機車，"
        "致原告受有右肱骨頸骨折，住院6日並接受手術。案經刑事庭判處過失傷害罪有罪。"
        "原告請求醫療費用111,506元、看護費用78,000元、機車修理費13,000元（工資8,645元、零件4,355元，機車出廠已逾13年）、"
        "精神慰撫金200,000元，共計402,506元（已領取強制汽車責任保險理賠金72,543元）。被告抗辯原告與有過失。"
    )
    r = client.post("/api/extract", json={"text": formal_text})
    assert r.status_code == 200, r.text
    ex = r.json()["extracted"]
    assert ex["injury_level"] == 2
    assert ex["hospital_days"] == 6
    assert ex["surgery"] is True
    assert "骨折" in ex["injury_chips"]
    assert ex["v_no_yield"] is True
    assert ex["claims_contributory"] is True
    assert ex["has_criminal"] is True
    assert ex["claim_medical"] == 111506
    assert ex["claim_care"] == 78000
    assert ex["claim_vehicle"] == 13000
    assert ex["claim_consolation"] == 200000
    assert ex["claim_amount"] == 402506
    assert ex["claim_vehicle_parts"] == 4355
    assert ex["claim_vehicle_labor"] == 8645
    assert ex["vehicle_age_years"] == 13.0
    assert ex["vehicle_type"] == "motorcycle"
    assert ex["insurance_deduction"] == 72543

    # 測試純財損無受傷案例
    r2 = client.post("/api/extract", json={"text": "雙方小客車擦撞無人受傷，僅車損修車費35,000元。"})
    assert r2.status_code == 200, r2.text
    ex2 = r2.json()["extracted"]
    assert ex2["injury_level"] == 0
    assert ex2["explicit_no_injury"] is True
    assert ex2["claim_vehicle"] == 35000
    assert ex2["claim_amount"] == 35000

