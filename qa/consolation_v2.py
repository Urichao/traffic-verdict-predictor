"""精神慰撫金 V2 規則只讀試算與抽樣工具（零額外依賴，支援指定任意 Parquet 或自動掃描分月檔）。

用法（從專案根目錄執行）：
    python -m qa.consolation_v2
    python -m qa.consolation_v2 cases-v2.parquet
    python -m qa.consolation_v2 data/processed/cases.parquet data/processed/cases_202608.parquet
"""
from __future__ import annotations

import argparse
import csv
import math
import random
import re
from collections import Counter
from datetime import datetime
from pathlib import Path

import pandas as pd

from parsing.extract_rules import extract_awarded_consolation
from parsing.numbers import find_amounts

TERM = r"慰撫金|慰藉金|非財產上之?損害"
OTHER = r"醫療費|醫藥費|看護費|交通費|修車|車損|工作損失|薪資損失|扶養費|喪葬費|利息|合計|總計|財產上之?損害賠償總額"
MULTI = r"各(?:以|為|得|應|給付|新臺幣|[一二兩三四五六七八九十\d])|分別|原告(?:等人|二人|兩人|三人)|原告[^，。]{1,8}、原告"
DENY = (
    r"不應|不予(?!揭露|公開)|不得|未予|非屬|無理由|駁回|並非|難認|尚非|無從|不宜|不相當|不准|否認|未能|"
    r"並無(?!不能注意)|若認|假設|縱認|不認|無庸|不可採|無據|難以|不足採|原審|上訴人|"
    r"被告(?:主張|辯稱|抗辯|認為)|原告(?:主張|認為|建議)|訴之聲明"
)
EXCESS = (
    r"[，,]逾此(?:部分|範圍|數額|金額|範疇)(?:之?(?:請求|主張))?[，,]?(?:則|並|為|則為)?"
    r"(?:無理由|不應准許|不應准予|屬無據|非屬相當|非可採|尚嫌過高|即屬過高)"
    r"(?:[，,](?:應予駁回|不應准許|不應准予|礙難准許))?$"
)


def candidate(text: str | None) -> tuple[int | None, str, str]:
    t = re.sub(r"\s+", "", text or "")
    if re.search(r"配偶權|侵害配偶|婚姻關係|婚姻之影響|誹謗|妨害名譽", t):
        return None, "案由待查", ""
    found: list[tuple[int, str, str]] = []
    for s in re.split(r"[。；;！？]", t):
        if not re.search(TERM, s):
            continue
        if re.search(MULTI, s):
            return None, "多人待查", ""
        core = re.sub(EXCESS, "", s)
        core = re.sub(r"，被告求予酌減，為不可採$", "", core)
        if re.search(DENY, core) or re.search(
            r"被告請求|被告建議|被告認|原告自認|原告表示|原告認|主張應|並未|無須|未認|難謂|不認同", core
        ):
            continue
        for value, i, j in find_amounts(core):
            pre, tail = core[:i], core[j:]
            terms = list(re.finditer(TERM, pre))
            if not terms:
                continue
            k = terms[-1].end()
            if i - k > 45 or re.search(OTHER, core[k:]):
                continue
            reduced = re.search(r"(?:酌減為|核減為|減為|酌定為|核定為|過高，應以請求)$", pre)
            if reduced and re.search(r"被告(?:請求|要求|求予)|原告請求酌減", pre):
                continue
            suffix = re.fullmatch(
                r"(?:之非財產上之?損害)?[，,]?(?:應|始)?為(?:相當|適當|妥適|允當|合理|公允)(?:，應予准許)?",
                tail,
            )
            permit = re.fullmatch(
                r"[，,]?(?:核屬相當，?)?應予准許|，為[^，]{1,35}所不爭執[^，]{0,35}，是原告此部分請求，應予准許",
                tail,
            )
            if reduced and (suffix or not tail):
                kind = "核減或酌定"
            elif suffix and re.fullmatch(r"(?:賠償)?(?:部分|數額)?[，,]?(?:應以|以|為)?", pre[k:]):
                kind = "認定適當"
            elif permit and not pre[k:].strip("，,"):
                kind = "准許"
            else:
                continue
            found.append((value, kind, core[max(0, k - 25) : j + 35]))
    if len(found) == 1:
        return found[0]
    return None, ("多個判准線索" if found else "未判定"), ""


def _write_csv(path: Path, rows: list[list]) -> None:
    with path.open("x", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["來源", "JID", "舊紀錄", "原規則重跑", "V2候選", "分類", "規則", "提醒", "法院理由節錄", "全文核對", "確認金額"])
        for row in rows:
            w.writerow(["'" + x if isinstance(x, str) and x.startswith(("=", "+", "-", "@")) else x for x in row])


def _discover_default_files(folder: Path) -> list[Path]:
    files: list[Path] = []
    main_pq = folder / "cases.parquet"
    if main_pq.exists():
        files.append(main_pq)
    monthly = sorted(p for p in folder.glob("cases_*.parquet") if re.fullmatch(r"cases_\d{6}\.parquet", p.name))
    files.extend(monthly)
    return files


def run(files: list[Path] | None = None, out_root: Path = Path("data/quality")) -> Path:
    targets = list(files) if files else _discover_default_files(Path("data/processed"))
    if not targets:
        raise FileNotFoundError("找不到任何可供分析的 Parquet 檔案")

    cols = ["jid", "awarded_consolation", "court_text", "main_text", "injury_level", "first_instance"]
    rows: list[list] = []
    seen: set[str] = set()

    for file in targets:
        if not file.exists():
            raise FileNotFoundError(f"找不到指定檔案：{file}")
        df = pd.read_parquet(file, columns=cols)
        for rec in df.itertuples(index=False):
            jid, a_raw, c_raw, m_raw, inj, fi = rec
            jid_s = str(jid or "").strip()
            if not jid_s or jid_s in seen:
                raise ValueError("JID 缺漏或重複，請先核對 " + jid_s)
            seen.add(jid_s)
            a = None if (a_raw is None or (isinstance(a_raw, float) and math.isnan(a_raw))) else float(a_raw)
            c = "" if (c_raw is None or (isinstance(c_raw, float) and math.isnan(c_raw))) else str(c_raw)
            m = "" if (m_raw is None or (isinstance(m_raw, float) and math.isnan(m_raw))) else str(m_raw)
            positive = a is not None and a > 0
            if not positive and not re.search(TERM, c):
                continue

            old = extract_awarded_consolation(c)
            v, why, excerpt = candidate(c)
            flags: list[str] = []
            if not fi:
                flags.append("審級")
            if not inj:
                flags.append("傷勢未知")
            if len(c) in (6000, 25000):
                flags.append("疑截斷")
            if re.search(MULTI, m):
                flags.append("主文疑多人")
            if not v and old and positive:
                if why != "未判定":
                    flags.append(why)
                why = "原規則保留：" + why
                v = old
            if not positive:
                status = "原規則亦有值待核" if old else ("新候選待核" if v else "未判定")
            else:
                status = "原正額未重現" if not v else ("原正額一致" if v == a else "金額衝突")
            rows.append([file.name, jid_s, a, old, v, status, why, "、".join(flags), excerpt, "", ""])

    out = out_root / datetime.now().strftime("v2-%Y%m%d-%H%M%S-%f")
    out.mkdir(parents=True)
    _write_csv(out / "comparison.csv", rows)

    new_candidates = [r for r in rows if r[5] == "新候選待核"]
    used: set[str] = set()
    rec_root = out_root / "recovery"
    if rec_root.exists():
        for path in rec_root.glob("*/sample.csv"):
            with path.open(encoding="utf-8-sig") as stream:
                used.update(r["jid"] for r in csv.DictReader(stream) if "jid" in r)
    sample = sorted((r for r in new_candidates if r[1] not in used), key=lambda r: r[1])
    random.Random(20261215).shuffle(sample)
    _write_csv(out / "review30.csv", sample[:30])

    print("來源檔案", [f.name for f in targets])
    print("不重複案件", len(seen))
    print("無正額但命中關鍵字", sum(not (r[2] and r[2] > 0) for r in rows))
    for key, n in Counter(r[5] for r in rows).items():
        print(key, n)
    print("新增重現舊金額", sum(r[5] == "原正額一致" and r[3] is None for r in rows))
    print("沿用原金額且案由或多人待核", sum(r[6].startswith("原規則保留") and "待查" in r[6] for r in rows))
    print("新候選規則", dict(Counter(r[6] for r in new_candidates)))
    print("抽查筆數", min(30, len(sample)))
    print("輸出", out)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="精神慰撫金 V2 規則試算與候選抽樣（只讀）")
    ap.add_argument("files", nargs="*", type=Path, help="指定 Parquet 檔；省略時自動掃描 data/processed/cases*.parquet")
    ap.add_argument("--out", type=Path, default=Path("data/quality"))
    args = ap.parse_args(argv)
    run(args.files or None, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
