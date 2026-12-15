import duckdb
import pandas as pd
import re
from pathlib import Path
from datetime import datetime
from collections import Counter

con = duckdb.connect()

df = con.execute("""
    SELECT
        jid,
        date,
        injury_level,
        claim_consolation,
        awarded_consolation,
        awarded_amount,
        court_text
    FROM read_parquet('data/processed/cases.parquet')
""").df()

output = Path("data/quality/recovery") / datetime.now().strftime("%Y%m%d-%H%M%S")
output.mkdir(parents=True, exist_ok=False)

term = r"慰撫金|慰藉金|非財產上損害"

approval = (
    r"為適當|為相當|酌定|酌減|應予准許|"
    r"為允當|為妥適|為合理|核屬相當"
)

negative = (
    r"不應|不予|不得|駁回|無理由|"
    r"尚非|非屬|難認|否認|並非"
)

amount = r"[0-9０-９,，.．一二三四五六七八九十百千萬億兩壹貳參肆伍陸柒捌玖拾佰仟零]+元"

other = (
    r"醫療費|看護費|交通費|修車費|"
    r"工作損失|薪資損失|合計|總計"
)

def classify(text):
    if not isinstance(text, str):
        return "E", ""

    text = re.sub(r"\s+", "", text)

    if not re.search(term, text):
        return "E", ""

    sentences = re.split(r"[。；;！？]", text)

    strong = []
    weak = []

    for sentence in sentences:
        if not re.search(term, sentence):
            continue

        if not re.search(approval, sentence):
            continue

        if not re.search(amount, sentence):
            continue

        weak.append(sentence)

        core = re.sub(
            r"，逾此(?:部分|範圍|數額)(?:之請求|之主張)?"
            r"[，,]?(?:則|為)?(?:無理由|不應准許|非屬相當)$",
            "",
            sentence
        )

        if re.search(negative, core):
            continue

        if re.search(other, core):
            continue

        if re.search(
            r"各|分別|被告主張|被告抗辯|原告主張",
            core
        ):
            continue

        if len(re.findall(amount, core)) != 1:
            continue

        pattern = (
            rf"(?:{term})"
            rf".{{0,25}}?"
            rf"(?:應以|以|酌定為|酌減為)"
            rf"{amount}"
            rf"(?:為適當|為相當|為允當|為妥適|為合理)"
        )

        if re.search(pattern, core):
            strong.append(sentence)

    if len(strong) == 1 and len(weak) == 1:
        return "A", strong[0][:500]

    if weak:
        return "B", weak[0][:500]

    if re.search(approval, text):
        return "C", ""

    return "D", ""


missing = df[
    df["awarded_consolation"].fillna(0) <= 0
].copy()

print("\n===== 開始分析 =====")
print("全部案件：", len(df))
print("待搜尋案件：", len(missing))

results = [
    classify(text)
    for text in missing["court_text"]
]

missing["分類"] = [x[0] for x in results]
missing["判決關鍵句"] = [x[1] for x in results]

counts = Counter(missing["分類"])

print("\n===== 潛在樣本分類結果 =====")

labels = {
    "A": "明確判准句型候選",
    "B": "金額與判准線索同句",
    "C": "同篇文章有相關線索",
    "D": "僅提到慰撫金",
    "E": "未找到相關文字"
}

for key, label in labels.items():
    print(f"{key}｜{label}：{counts[key]:,} 筆")

print("\n===== 優先人工審查 =====")
print("A+B類：", counts["A"] + counts["B"])

columns = [
    "jid",
    "date",
    "injury_level",
    "claim_consolation",
    "awarded_amount",
    "分類",
    "判決關鍵句"
]

candidates = missing[
    missing["分類"] != "E"
][columns].copy()

candidates = candidates.sort_values("分類")

candidates.to_csv(
    output / "candidates.csv",
    index=False,
    encoding="utf-8-sig"
)

samples = []

for category in ["A", "B"]:
    group = candidates[
        candidates["分類"] == category
    ]

    if len(group):
        samples.append(
            group.sample(
                min(15, len(group)),
                random_state=42
            )
        )

sample = (
    pd.concat(samples, ignore_index=True)
    if samples else candidates.head(0).copy()
)

sample["人工確認"] = ""
sample["正確慰撫金"] = ""
sample["備註"] = ""

sample.to_csv(
    output / "sample.csv",
    index=False,
    encoding="utf-8-sig"
)

df["判決月份"] = (
    df["date"]
    .astype(str)
    .str.replace(r"\D", "", regex=True)
    .str[:6]
)

monthly = df.groupby("判決月份").agg(
    案件數=("jid", "size"),
    正額慰撫金數=(
        "awarded_consolation",
        lambda x: (x > 0).sum()
    )
)

monthly.to_csv(
    output / "months.csv",
    encoding="utf-8-sig"
)

print("\n===== 每月案件統計 =====")
print(monthly.to_string())

print("\n===== 分析完成 =====")
print("輸出位置：", output.resolve())
print("人工抽查樣本：", len(sample))
print("原始資料未修改")
