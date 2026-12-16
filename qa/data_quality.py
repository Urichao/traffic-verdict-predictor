"""只讀判決資料品質初篩與月份統計工具（零額外依賴，直接使用專案既有的 pandas/pyarrow）。

用法（從專案根目錄執行）：
    python -m qa.data_quality
    python -m qa.data_quality cases-v2.parquet --out data/quality
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import math
import re
from collections import Counter
from datetime import datetime
from html import escape
from pathlib import Path

import pandas as pd

from crawler.filters import (
    DAMAGE_TITLE_RE,
    TRAFFIC_TEXT_RE,
    TRAFFIC_TITLE_RE,
    is_first_instance,
    parse_jid,
)
from parsing.extract_rules import extract_awarded_consolation

FIELDS = (
    "jid",
    "date",
    "title",
    "first_instance",
    "injury_level",
    "claim_consolation",
    "awarded_consolation",
    "claim_amount",
    "awarded_amount",
    "facts_text",
    "court_text",
    "main_text",
    "plaintiff_rest_months",
    "plaintiff_monthly_income",
    "plaintiff_labor_loss_ratio",
)
HEADER = ["行號", "JID", "狀態", "原慰撫金", "重跑慰撫金", "比對", "傷勢等級", "同文組", "原因"]
NON_TRAFFIC_SCOPE_RE = re.compile(
    r"侵害配偶|配偶權|配偶身分|配偶關係|名譽權|妨害名譽|恐嚇取財|誹謗|誣告|毀棄損壞等犯意"
)


def num(v) -> float | None:
    try:
        n = float(v)
        return n if math.isfinite(n) else None
    except (TypeError, ValueError):
        return None


def string(v) -> str:
    if v is None:
        return ""
    if isinstance(v, float) and math.isnan(v):
        return ""
    return str(v).strip()


def _safe_csv_cell(val):
    if isinstance(val, str) and val.startswith(("=", "+", "-", "@")):
        return "'" + val
    return val


def keys(r: dict) -> tuple[str, str]:
    parts = [re.sub(r"\s+", "", string(r[k])) for k in ("facts_text", "court_text", "main_text")]
    return string(r["jid"]), hashlib.sha256("\0".join(parts).encode()).hexdigest() if any(parts) else ""


def check(r: dict, repeated: bool, same: bool) -> tuple[str, int | None, str, list[str]]:
    issues: list[str] = []
    exclude: list[str] = []
    j = string(r["jid"])
    meta = parse_jid(j)
    code = meta["court_code"]
    if not re.fullmatch(r"[A-Z]{3}[VMA]", code) or not meta["case_type"] or not meta["year"] or not meta["case_no"]:
        issues.append("識別碼待查")
    elif not code.endswith("V"):
        exclude.append("非民事")
    if repeated:
        issues.append("JID重複")
    if same:
        issues.append("三段同文")
    fi = string(r["first_instance"]).lower()
    if fi in ("false", "0", "0.0"):
        exclude.append("非一審標記")
    elif fi not in ("true", "1", "1.0") or not is_first_instance(meta["case_type"]):
        issues.append("審級待查")

    t, f, c, m = [string(r[k]) for k in ("title", "facts_text", "court_text", "main_text")]
    if not DAMAGE_TITLE_RE.search(t) or (not TRAFFIC_TITLE_RE.search(t) and len(set(TRAFFIC_TEXT_RE.findall(f + c))) < 3):
        issues.append("交通賠償關聯待查")
    if NON_TRAFFIC_SCOPE_RE.search(t + f + c):
        issues.append("疑非車禍案由(配偶/名譽)")
    if not f or not c or not m:
        issues.append("缺判決段落")
    if len(f) <= 100 or re.search(r"詳見附件|引用.{0,18}(?:起訴狀|書狀)", f):
        issues.append("案情短或引用附件")
    if any(len(x) in (6000, 25000) for x in (f, c)):
        issues.append("疑似截斷")
    if re.search(r"本院審酌|本院認為|本院認定|本院之判斷|應予准許|應予駁回|應酌減為|得心證之理由|判決如主文|被告應給付原告", f):
        issues.append("案情疑混入裁判結果")
    if re.search(r"原告(?:二|兩|三|等|各|分別)|各給付|分別給付|原告.{1,10}、原告", m + c):
        issues.append("疑多人")

    for k in (
        "claim_amount",
        "awarded_amount",
        "claim_consolation",
        "awarded_consolation",
        "plaintiff_monthly_income",
        "plaintiff_rest_months",
        "plaintiff_labor_loss_ratio",
    ):
        raw_v = r.get(k)
        if raw_v is None or (isinstance(raw_v, float) and math.isnan(raw_v)):
            continue
        n = num(raw_v)
        if n is None or n < 0 or (k.endswith("ratio") and n > 1):
            issues.append(k + "值異常")

    a = num(r["awarded_consolation"])
    b = extract_awarded_consolation(c)
    status = "未重現" if b is None else ("一致" if a == b else "不同")
    if a is None or a <= 0:
        if b:
            issues.append("新抓到正額待核")
        else:
            exclude.append("無正額紀錄")
        status = "新候選" if b else "無正額"
    else:
        if num(r["injury_level"]) not in (1, 2, 3, 4):
            issues.append("傷勢零或未知")
        if status != "一致":
            issues.append("慰撫金" + status)
        if a >= 1_000_000:
            issues.append("高額抽查")
        total = num(r["awarded_amount"])
        if total is None or a > total:
            issues.append("核對總額及扣抵")
        claim = num(r["claim_consolation"])
        if claim and a > claim:
            issues.append("高於請求")

    # 排除僅限正額模型；保留所有旗標，不修改來源資料。
    return ("EXCLUDE" if exclude else "REVIEW" if issues else "PASS"), b, status, exclude + issues


def run(src: Path, root: Path) -> Path:
    df = pd.read_parquet(src)
    required = [c for c in FIELDS if c != "date"]
    missing = set(required) - set(df.columns)
    if missing:
        raise ValueError("缺欄位 " + str(sorted(missing)))
    if "date" not in df.columns:
        df["date"] = ""
    rows = df[list(FIELDS)].to_dict("records")

    ids: Counter[str] = Counter()
    texts: Counter[str] = Counter()
    pairs = [keys(r) for r in rows]
    for j, h in pairs:
        if j:
            ids[j] += 1
        if h:
            texts[h] += 1

    output = root / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    output.mkdir(parents=True)
    groups: dict[str, list] = {s: [] for s in ("PASS", "REVIEW", "EXCLUDE")}
    counts: Counter[str] = Counter()
    matches: Counter[str] = Counter()
    for i, (r, (j, h)) in enumerate(zip(rows, pairs), 1):
        s, b, state, flags = check(r, ids[j] > 1, texts[h] > 1)
        a = num(r["awarded_consolation"])
        if a and a > 0:
            matches[state] += 1
        counts.update(flags)
        groups[s].append([
            i,
            _safe_csv_cell(j),
            s,
            a,
            b,
            state,
            num(r["injury_level"]),
            h[:16] if texts[h] > 1 else "",
            "；".join(flags),
        ])

    for s, name in zip(groups, ("passed", "review", "excluded")):
        with (output / f"{name}.csv").open("x", encoding="utf-8-sig", newline="") as stream:
            w = csv.writer(stream)
            w.writerow(HEADER)
            w.writerows(groups[s])

    # 同步輸出每月案件與正額慰撫金分布（整合自原 recover_candidates.py）
    ym = df["date"].astype(str).str.replace(r"\D", "", regex=True).str[:6]
    pos_series = pd.to_numeric(df["awarded_consolation"], errors="coerce").fillna(0) > 0
    monthly = (
        pd.DataFrame({"判決月份": ym, "正額慰撫金": pos_series})
        .groupby("判決月份")
        .agg(案件數=("正額慰撫金", "size"), 正額慰撫金數=("正額慰撫金", "sum"))
    )
    monthly.to_csv(output / "months.csv", encoding="utf-8-sig")

    lines = [
        f"來源檔案 {src.name}",
        f"總列數 {len(rows)}",
        f"原正額紀錄 {sum(matches.values())}",
        *[f"正額{k} {matches[k]}" for k in ("一致", "不同", "未重現")],
        *[f"{k} {len(v)}" for k, v in groups.items()],
        f"距 2000 筆正額 PASS 候選尚差 {max(0, 2000 - len(groups['PASS']))}",
    ]
    info = (
        "PASS 是待抽驗的正額候選。REVIEW 需人工核對。EXCLUDE 僅排除於本次正額初篩，仍可用於其他任務。"
        "比對一致不保證標註正確。高額抽查門檻為 100 萬元。"
    )
    report = (
        '<meta charset="utf-8"><title>慰撫金初篩</title>'
        "<style>body{max-width:740px;margin:4em auto;font:16px/1.7 sans-serif;color:#183650}"
        "li{border-bottom:1px solid #dde;padding:3px 0}</style>"
        "<h1>慰撫金樣本初篩報告</h1>"
        + info
        + "<ul>"
        + "".join(f"<li>{escape(x)}</li>" for x in lines)
        + "</ul><h2>全體旗標（可重疊）</h2><ul>"
        + "".join(f"<li>{escape(k)}　{v}</li>" for k, v in counts.most_common())
        + "</ul>"
    )
    (output / "report.html").write_text(report, encoding="utf-8")
    print(*lines, output, sep="\n")
    return output


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="判決資料品質初篩（只讀，不修改原始資料）")
    p.add_argument("source", nargs="?", type=Path, default=Path("data/processed/cases.parquet"))
    p.add_argument("--out", type=Path, default=Path("data/quality"))
    args = p.parse_args(argv)
    run(args.source, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
