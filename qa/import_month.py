import json
import sys
import re
import duckdb
import pandas as pd

from pathlib import Path
from collections import Counter
from parsing.extract_rules import extract_case

if len(sys.argv) != 2:
    raise SystemExit("使用方式：python3 -m qa.import_month 202608")

month = sys.argv[1]

if not re.fullmatch(r"\d{4}(0[1-9]|1[0-2])", month):
    raise SystemExit("月份格式錯誤")

folder = Path("data/processed")
source = Path(f"data/interim/{month}.jsonl")
output = folder / f"cases_{month}.parquet"
temp = folder / f"cases_{month}.tmp.parquet"

if not source.exists():
    raise SystemExit(f"找不到原始資料：{source}")

if output.exists() or temp.exists():
    raise SystemExit("輸出檔或暫存檔已存在，停止以避免覆蓋。")

con = duckdb.connect()

old_files = [folder / "cases.parquet"]

old_files += [
    p for p in folder.glob("cases_*.parquet")
    if re.fullmatch(r"cases_\d{6}\.parquet", p.name)
]

old_ids = set()
old_positive = set()

for path in old_files:
    records = con.execute(
        "SELECT jid, awarded_consolation FROM read_parquet(?)",
        [str(path)]
    ).fetchall()

    for jid, amount in records:
        if jid:
            old_ids.add(jid)
            if amount is not None and amount > 0:
                old_positive.add(jid)

print("\n===== 原有資料 =====")
print("既有不重複案件：", len(old_ids))
print("既有正額慰撫金：", len(old_positive))

rows = []
seen = set()
errors = []
stats = Counter()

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
            errors.append({
                "line": i,
                "jid": jid,
                "error": str(e)
            })

        if i % 200 == 0:
            print(f"已處理 {i} 筆...")

if errors:
    pd.DataFrame(errors).to_csv(
        f"data/interim/errors_{month}.csv",
        index=False,
        encoding="utf-8-sig"
    )

if not rows:
    raise SystemExit("沒有新增案件，請檢查資料或錯誤紀錄。")

df = pd.DataFrame(rows)

df["injury_terms"] = df["injury_terms"].apply(
    lambda x: "、".join(x) if isinstance(x, list) else x
)

assert df["jid"].is_unique
assert not set(df["jid"]) & old_ids

print("\n===== 使用 DuckDB 儲存資料 =====")

con.register("new_cases", df)

con.execute(f"""
    COPY new_cases
    TO '{temp.as_posix()}'
    (FORMAT PARQUET, COMPRESSION ZSTD)
""")

check = con.execute("""
    SELECT
        COUNT(*),
        COUNT(DISTINCT jid),
        COUNT(*) FILTER (
            WHERE awarded_consolation > 0
        )
    FROM read_parquet(?)
""", [str(temp)]).fetchone()

assert check[0] == len(df)
assert check[1] == len(df)

temp.rename(output)

positive = check[2]

print("\n===== 本月處理結果 =====")
print("原始案件數：", stats["total"])
print("與既有資料重複：", stats["old_duplicate"])
print("本月內部重複：", stats["new_duplicate"])
print("缺少JID：", stats["missing"])
print("缺少判決全文：", stats["empty_text"])
print("非第一審：", stats["not_first"])
print("解析失敗：", len(errors))
print("成功新增案件：", len(df))
print("特徵欄位數：", len(df.columns))

print("\n===== 慰撫金擷取 =====")
print("新增正額慰撫金：", positive)
print("正額紀錄占比：", round(positive / len(df) * 100, 2), "%")

print("\n===== 傷勢分布 =====")
print(df["injury_level"].value_counts().sort_index())

print("\n===== 資料集擴充進度 =====")
print("原有案件：", len(old_ids))
print("新增案件：", len(df))
print("合計案件：", len(old_ids) + len(df))
print("原有正額慰撫金：", len(old_positive))
print("新增正額慰撫金：", positive)
print("合計正額慰撫金：", len(old_positive) + positive)
print("距離2000筆正額紀錄尚差：",
      max(0, 2000 - len(old_positive) - positive))

print("\n===== 儲存成功 =====")
print("檔案：", output.resolve())
print("檔案大小：", round(output.stat().st_size / 1024 / 1024, 2), "MB")
print("重新讀取驗證成功！")
print("原始資料集未修改。")

con.close()
