"""精神慰撫金離線人工覆核網頁產生器（零額外依賴，防 XSS 與安全檔名驗證）。

用法：
    python -m qa.review_v2 [path/to/comparison.csv]
"""
from __future__ import annotations

import csv
import json
import re
import sys
import webbrowser
from collections import Counter
from datetime import datetime
from pathlib import Path

import pandas as pd


def _resolve_parquet_path(name: str, root: Path) -> Path:
    if not re.fullmatch(r"cases(?:[-_][0-9A-Za-z]+)?\.parquet", name):
        raise ValueError(f"不允許的來源檔名：{name}")
    for candidate in (root / "processed" / name, Path(name)):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"找不到來源 Parquet：{name}")


def build(source: Path, root: Path = Path("data")) -> Path:
    with source.open(encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if r["分類"] in ("金額衝突", "新候選待核")]
    ids = {r["JID"] for r in rows}
    if not ids or len(ids) != len(rows) or "" in ids:
        raise ValueError("無候選或 JID 異常")

    docs: dict[str, list[str]] = {}
    cols = ["jid", "title", "main_text", "facts_text", "court_text"]
    for name in sorted({r["來源"] for r in rows}):
        pq_path = _resolve_parquet_path(name, root)
        df = pd.read_parquet(pq_path, columns=cols)
        sub = df[df["jid"].astype(str).isin(ids)]
        for rec in sub.itertuples(index=False):
            j = str(rec[0])
            if j in docs:
                raise ValueError("重複 JID " + j)
            docs[j] = [name] + [str(x or "") for x in rec[1:]]

    raw: dict[str, str] = {}
    interim_dir = root / "interim"
    if interim_dir.exists():
        for path in sorted(interim_dir.glob("[0-9]" * 6 + ".jsonl")):
            with path.open(encoding="utf-8-sig") as f:
                for line in f:
                    if not line.strip():
                        continue
                    d = json.loads(line)
                    j = d.get("JID")
                    if j in ids and (d.get("JFULL") or "").strip():
                        if j in raw and raw[j] != d["JFULL"]:
                            raise ValueError("全文版本不同 " + j)
                        raw[j] = d["JFULL"]

    for r in rows:
        j = r["JID"]
        if j not in docs or docs[j][0] != r["來源"]:
            raise ValueError("來源不符 " + j)
        _, r["案由"], r["主文"], r["案情"], r["法院理由"] = docs[j]
        r["原始全文"] = raw.get(j, "")
        bad = re.search(r"\d[,，]\d{4,}元", r["法院理由節錄"])
        r["排序"] = 0 if r["分類"] == "金額衝突" else (1 if bad else (2 if r["提醒"] else 3))
        if bad:
            r["提醒"] += " 金額格式異常"

    rows.sort(key=lambda r: (r["排序"], r["JID"]))
    dest = source.parent / ("review-" + datetime.now().strftime("%Y%m%d-%H%M%S-%f") + ".html")
    with dest.open("x", encoding="utf-8") as f:
        f.write(PAGE.replace("__DATA__", json.dumps(rows, ensure_ascii=False).replace("<", r"\u003c")))

    print("案件", len(rows), "有 JFULL", len(raw), "僅節錄", len(rows) - len(raw))
    print("衝突、格式異常、其他提醒、一般候選", *[Counter(r["排序"] for r in rows)[i] for i in range(4)])
    print(dest)
    return dest


PAGE = """<!doctype html><html lang=zh-Hant><meta charset=utf-8><title>慰撫金覆核</title>
<style>body{background:#f4f6fa;color:#173451;font:16px/1.75 system-ui;margin:2% auto;width:min(94%,1060px)}
header,section,details{background:white;border-radius:12px;padding:14px 20px;margin:10px 0}
button,select,input{font:inherit;padding:5px 9px;border:1px solid #bccad7;border-radius:7px;max-width:95%}
button{cursor:pointer;background:#174973;color:white}summary{cursor:pointer;font-weight:bold}article{white-space:pre-wrap;overflow-wrap:anywhere}strong{color:#a13a15}mark{background:#ffe7a1}#pick{width:100%}#note{width:94%}</style>
<h2>精神慰撫金 · 案件覆核</h2>
<header><button id=prev>上一筆</button> <button id=next>下一筆</button> <span id=count></span>
<select id=pick></select><strong id=meta></strong><div id=money></div></header>
<section>核對同一位原告的慰撫金，區分請求、法院認定與扣抵後總額。僅有節錄時請另查原判決。<br>
<select id=state><option>待核</option><option>需查原判決</option><option>全文確認</option><option>排除</option></select>
<input id=amt placeholder="確認金額（整數元）" inputmode=numeric><br><input id=note placeholder="填寫核對段落、原告歸屬或排除原因">
<br><button id=save>匯出進度 JSON</button> <button id=load>載入進度</button><input type=file id=file hidden accept=".json">
<br>進度暫存在本頁，關閉前請匯出。進度檔不含判決本文。</section>
<div id=body></div>
<script>
const rows=__DATA__, $=id=>document.getElementById(id), fields=['state','amt','note'];
let i=0,dirty=false,answers=rows.map(r=>['待核','','']);
function counts(){$('count').textContent=(i+1)+' / '+rows.length+'　全文確認 '+answers.filter(a=>a[0]=='全文確認'&&/^[1-9][0-9]*$/.test(a[1])&&a[2].trim()).length}
rows.forEach((r,k)=>$('pick').add(new Option((k+1)+' · '+r.JID+' · '+r.分類+' '+r.提醒,k)));
function show(n){
 i=Math.min(rows.length-1,Math.max(n,0));let r=rows[i];$('pick').value=i;counts();
 fields.forEach((id,k)=>$(id).value=answers[i][k]);
 $('meta').textContent=(r.原始全文?'有 JFULL 原文':'僅資料集節錄')+'　'+(r.案由||'')+'　'+r.提醒;
 $('money').textContent='舊紀錄 '+(r.舊紀錄||'未記錄')+'　V2 候選 '+r.V2候選+' 元　'+r.規則;
 $('body').replaceChildren();
 for(let key of ['法院理由節錄','主文','案情','法院理由','原始全文']){
 if(!r[key])continue;
 let d=document.createElement('details'),s=document.createElement('summary'),p=document.createElement('article');
 d.open=key=='法院理由節錄';s.textContent=key;
 r[key].split(/(慰撫金|慰藉金|非財產上之?損害|核減為|酌減為)/).forEach((v,k)=>{if(k%2){let m=document.createElement('mark');m.textContent=v;p.append(m)}else p.append(v)});
 d.append(s,p);$('body').append(d)}
}
fields.forEach((id,k)=>$(id).oninput=()=>{answers[i][k]=$(id).value;dirty=true;counts()});
$('pick').onchange=e=>show(+e.target.value);$('prev').onclick=()=>show(i-1);$('next').onclick=()=>show(i+1);
$('save').onclick=()=>{
 let bad=answers.findIndex(a=>a[0]=='全文確認'&&(!/^[1-9][0-9]*$/.test(a[1])||!a[2].trim()));
 if(bad>=0){show(bad);alert('全文確認需填入正整數金額及核對依據，未確定請改為待核');return}
 let a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(rows.map((r,k)=>({JID:r.JID,V2:r.V2候選,review:answers[k]})))],{type:'application/json'}));a.download='review-'+Date.now()+'.json';a.click();dirty=false};
$('load').onclick=()=>{if(!dirty||confirm('載入會替換未匯出的進度，繼續？')){$('file').value='';$('file').click()}};
$('file').onchange=async e=>{try{let p=JSON.parse(await e.target.files[0].text());
if(!Array.isArray(p)||p.length!==rows.length||!p.every((v,k)=>v.JID===rows[k].JID&&v.V2===rows[k].V2候選&&Array.isArray(v.review)&&v.review.length===3&&v.review.every(x=>typeof x=='string')&&Array.from($('state').options).some(o=>o.value===v.review[0])))throw Error();
answers=p.map(v=>v.review);dirty=false;show(i)}catch{alert('檔案格式或案件不符')}};
window.onbeforeunload=e=>{if(dirty){e.preventDefault();e.returnValue=''}};show(0)
</script></html>"""


def main(argv=None) -> int:
    src = Path(argv[0]) if argv else max(Path("data/quality").glob("v2-*/comparison.csv"))
    webbrowser.open(build(src).resolve().as_uri())
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
