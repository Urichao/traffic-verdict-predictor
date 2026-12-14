"""資安防護回歸測試：驗證路徑穿越、XXE/ZIP 炸彈、上傳大小、授權檢查、標頭、XSS 與金鑰外洩防呆。"""
from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api.main import app
import deploy_github

ROOT = Path(__file__).resolve().parents[1]
client = TestClient(app)


def test_security_headers_present():
    r = client.get("/")
    assert r.status_code == 200
    assert r.headers.get("x-content-type-options") == "nosniff"
    assert r.headers.get("x-frame-options") == "DENY"
    assert r.headers.get("referrer-policy") == "no-referrer"
    assert "default-src 'self'" in (r.headers.get("content-security-policy") or "")
    assert "object-src 'none'" in (r.headers.get("content-security-policy") or "")


def test_static_asset_path_traversal_blocked():
    for bad_path in (
        "/..%2Fartifacts%2Fmetrics.json",
        "/..%2Fexperiments%2Fpure_llm_vs_lgbm_30.json",
        "/secret.json",
        "/unknown.js",
    ):
        r = client.get(bad_path)
        assert r.status_code == 404, f"{bad_path} should return 404, got {r.status_code}"

    assert client.get("/engine.js").status_code == 200
    assert client.get("/model_bundle.json").status_code == 200


def test_status_does_not_leak_internal_llm_url():
    r = client.get("/api/status")
    assert r.status_code == 200
    data = r.json()
    assert "llm_url" not in data
    assert "llm_configured" in data
    assert data["llm_mode"] in ("local", "remote")


def test_reload_requires_admin_token_when_configured(monkeypatch):
    monkeypatch.setenv("ADMIN_RELOAD_TOKEN", "test-secret-admin-token")
    r_no = client.post("/api/reload")
    assert r_no.status_code == 403
    r_bad = client.post("/api/reload", headers={"X-Admin-Token": "wrong-token"})
    assert r_bad.status_code == 403


def test_upload_rejects_xxe_docx_and_sanitizes_filename():
    buf = io.BytesIO()
    xxe_xml = (
        '<?xml version="1.0"?>'
        '<!DOCTYPE foo [<!ENTITY xxe SYSTEM "file:///etc/passwd">]>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        '<w:body><w:p><w:r><w:t>&xxe;</w:t></w:r></w:p></w:body></w:document>'
    )
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("word/document.xml", xxe_xml.encode("utf-8"))
    r = client.post(
        "/api/upload-text",
        files={"file": ("evil.docx", buf.getvalue(), "application/vnd.openxmlformats-officedocument.wordprocessingml.document")},
    )
    assert r.status_code == 400
    assert "etc/passwd" not in r.text

    # 測試路徑型檔名會被清洗為純檔名
    r_txt = client.post(
        "/api/upload-text",
        files={"file": ("../../traversal_case.txt", "被告闖紅燈撞傷原告，醫療費5萬元。".encode("utf-8"), "text/plain")},
    )
    assert r_txt.status_code == 200
    assert r_txt.json()["filename"] == "traversal_case.txt"

    # 測試不支援副檔名會被拒絕
    r_bad = client.post(
        "/api/upload-text",
        files={"file": ("payload.html", b"<script>alert(1)</script>", "text/html")},
    )
    assert r_bad.status_code == 400


def test_upload_rejects_oversized_file():
    big = b"a" * (10 * 1024 * 1024 + 1024)
    r = client.post("/api/upload-text", files={"file": ("big.txt", big, "text/plain")})
    assert r.status_code == 413


def test_input_length_limits_and_jid_validation():
    huge_text = "車禍" * 15_000  # 30,000 chars > 20,000 limit
    assert client.post("/api/extract", json={"text": huge_text}).status_code == 422
    assert client.post("/api/predict", json={"text": huge_text}).status_code == 422

    assert client.get("/api/case/" + "A" * 130).status_code == 400


def test_static_bundle_and_frontend_security_hygiene():
    bundle = json.loads((ROOT / "web" / "model_bundle.json").read_text(encoding="utf-8"))
    assert "cloud_key_b64" not in bundle

    eng = (ROOT / "web" / "engine.js").read_text(encoding="utf-8")
    assert "cloud_key_b64" not in eng
    assert "?key=" not in eng and "&key=" not in eng
    assert "x-goog-api-key" in eng
    assert "sessionStorage" in eng

    html = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
    assert "safeExternalUrl" in html
    assert 'integrity="sha384-' in html
    assert 'esc((r.extracted.injury_terms||[]).join("、")||"無特定詞")' in html


def test_deploy_github_prepush_secret_scanner_blocks_leaks():
    # 以分段組字避免測試檔本身觸發靜態掃描
    fake_google = ("AIza" + "Sy" + "A" * 33).encode("ascii")
    with pytest.raises(RuntimeError):
        deploy_github.assert_no_secrets([("demo.txt", fake_google)])

    fake_hf = ("hf_" + "B" * 34).encode("ascii")
    with pytest.raises(RuntimeError):
        deploy_github.assert_no_secrets([("demo.txt", fake_hf)])

    with pytest.raises(RuntimeError):
        deploy_github.assert_no_secrets([("web/model_bundle.json", b'{"cloud_key_b64":"abc"}')])
