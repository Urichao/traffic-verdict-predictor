"""分月判決暫存匯入工具（跨月去重且不覆蓋主檔 cases.parquet，供 QA 審查後再由 ingest.py 併入）。

用法：
    python -m qa.import_month 202608
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import pandas as pd

from parsing.extract_rules import extract_case


def _load_existing_ids(folder: Path) -> tuple[set[str], set[str]]:
    files = []
    main_pq = folder / "cases.parquet"
    if main_pq.exists():
        files.append(main_pq)
    files.extend(sorted(p for p in folder.glob("cases_*.parquet") if re.fullmatch(r"cases_\d{6}\.parquet", p.name)))

    old_ids: set[str] = set()
    old_positive: set[str] = set()
    for path in files:
        df = pd.read_parquet(path, columns=["jid", "awarded_consolation"])
        for jid, amt in df.itertuples(index=False):
            if jid:
                j = str(jid)
                old_ids.add(j)
                if pd.notna(amt) and float(amt) > 0:
                    old_positive.add(j)
    return old_ids, old_positive


def import_month(month: str, processed_dir: Path = Path("data/processed"), interim_dir: Path = Path("data/interim")) -> Path:
    if not re.fullmatch(r"\d{4}(0[1-9]|1[0-2])", month):
        raise SystemExit("月份格式錯誤，請輸入 YYYYMM（例如 202608）")

    source = interim_dir / f"{month}.jsonl"
    output = processed_dir / f"cases_{month}.parquet"
    temp = processed_dir / f"cases_{month}.tmp.parquet"

    if not source.exists():
        raise SystemExit(f"找不到原始資料：{source}")
    if output.exists() or temp.exists():
        raise SystemExit("輸出檔或暫存檔已存在，停止以避免覆蓋。")

    old_ids, old_positive = _load_existing_ids(processed_dir)
    print(f"\n===== 原有資料 =====\n既有不重複案件：{len(old_ids)}\n既有正額慰撫金：{len(old_positive)}")

    rows: list[dict] = []
    seen: set[str] = set()
    errors: list[dict] = []
    stats: Counter[str] = Counter()

    print(f"\n===== 開始處理 {month} =====")
    with source.open(encoding="utf-8-sig") as f:
        for i, line in enumerate(f, 1):
            if not line.strip():
                continue
            stats["total"] += 1
            jid = ""
            try:
                doc = json.loads(line)
                jid = (doc.get("JID") or "").strip()
                if not jid:
                    stats["missing"] += 1
                    continue
                if jid in old_ids:
                    stats["old_duplicate"] += 1
                    continue
                if jid in seen:
                    stats["new_duplicate"] += 1
                    continue
                if not (doc.get("JFULL") or "").strip():
                    stats["empty_text"] += 1
                    continue
                doc["JID"] = jid
                result = extract_case(doc)
                if not result.get("first_instance"):
                    stats["not_first"] += 1
                    continue
                rows.append(result)
                seen.add(jid)
            except Exception as e:
                errors.append({"line": i, "jid": jid, "error": str(e)})
            if i % 200 == 0:
                print(f"已處理 {i} 筆...")

    if errors:
        pd.DataFrame(errors).to_csv(interim_dir / f"errors_{month}.csv", index=False, encoding="utf-8-sig")
    if not rows:
        raise SystemExit("沒有新增案件，請檢查資料或錯誤紀錄。")

    df = pd.DataFrame(rows)
    df["injury_terms"] = df["injury_terms"].apply(lambda x: "、".join(x) if isinstance(x, list) else x)
    assert df["jid"].is_unique
    assert not (set(df["jid"].astype(str)) & old_ids)

    df.to_parquet(temp, index=False, compression="zstd")
    verify_df = pd.read_parquet(temp, columns=["jid", "awarded_consolation"])
    assert len(verify_df) == len(df) and verify_df["jid"].nunique() == len(df)
    temp.rename(output)

    positive = int((pd.to_numeric(verify_df["awarded_consolation"], errors="coerce").fillna(0) > 0).sum())
    print(f"\n===== {month} 處理完成 =====")
    print(f"原始 {stats['total']} 筆 → 淨新增 {len(df)} 筆（舊重複 {stats['old_duplicate']}、月內重複 {stats['new_duplicate']}、非一審 {stats['not_first']}、失敗 {len(errors)}）")
    print(f"新增正額慰撫金：{positive} 筆（合計 {len(old_positive) + positive} 筆）")
    print(f"已安全儲存至：{output.resolve()}（{output.stat().st_size / 1024 / 1024:.2f} MB；未更動主檔 cases.parquet）")
    return output


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="分月判決暫存匯入與跨月去重（不更動主檔 cases.parquet）")
    ap.add_argument("month", help="目標月份 YYYYMM，例如 202608")
    args = ap.parse_args(argv)
    import_month(args.month)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
