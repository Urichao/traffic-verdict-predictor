"""Read-only pre-screen of positive consolation awards. Run from repo root."""
import argparse, csv, hashlib, math, re
from collections import Counter
from datetime import datetime
from pathlib import Path
from html import escape
import duckdb
from crawler.filters import is_first_instance, parse_jid, TRAFFIC_TEXT_RE, TRAFFIC_TITLE_RE, DAMAGE_TITLE_RE
from parsing.extract_rules import extract_awarded_consolation

FIELDS = """jid title first_instance injury_level claim_consolation awarded_consolation
claim_amount awarded_amount facts_text court_text main_text plaintiff_rest_months
plaintiff_monthly_income plaintiff_labor_loss_ratio""".split()
HEADER = ['行號','JID','狀態','原慰撫金','重跑慰撫金','比對','傷勢等級','同文組','原因']
def num(v):
    try:
        n=float(v)
        return n if math.isfinite(n) else None
    except (TypeError,ValueError):
        return None

def string(v):
    return str(v or '').strip()

def keys(r):
    parts=[re.sub(r'\s+','',string(r[k])) for k in ('facts_text','court_text','main_text')]
    return string(r['jid']), hashlib.sha256('\0'.join(parts).encode()).hexdigest() if any(parts) else ''

def check(r, repeated, same):
    issues, exclude=[],[]
    j=string(r['jid'])
    meta=parse_jid(j)
    code=meta['court_code']
    if not re.fullmatch('[A-Z]{3}[VMA]',code) or not meta['case_type'] or not meta['year'] or not meta['case_no']:
        issues.append('識別碼待查')
    elif not code.endswith('V'):
        exclude.append('非民事')
    if repeated: issues.append('JID重複')
    if same: issues.append('三段同文')
    fi=str(r['first_instance']).lower()
    if fi in ('false','0','0.0'): exclude.append('非一審標記')
    elif fi not in ('true','1','1.0') or not is_first_instance(meta['case_type']):
        issues.append('審級待查')
    t,f,c,m=[string(r[k]) for k in ('title','facts_text','court_text','main_text')]
    if not DAMAGE_TITLE_RE.search(t) or (not TRAFFIC_TITLE_RE.search(t) and len(set(TRAFFIC_TEXT_RE.findall(f+c)))<3):
        issues.append('交通賠償關聯待查')
    if not f or not c or not m: issues.append('缺判決段落')
    if len(f)<=100 or re.search('詳見附件|引用.{0,18}起訴狀',f): issues.append('案情短或引用附件')
    if any(len(x) in (6000,25000) for x in (f,c)): issues.append('疑似截斷')
    if re.search('本院審酌|本院認為|本院認定|應予准許|應予駁回|判決如主文|被告應給付原告',f):
        issues.append('案情疑混入裁判結果')
    if re.search('原告(?:二|兩|三|等|各|分別)|各給付|分別給付|原告.{1,10}、原告',m+c):
        issues.append('疑多人')
    for k in ('claim_amount','awarded_amount','claim_consolation','awarded_consolation','plaintiff_monthly_income','plaintiff_rest_months','plaintiff_labor_loss_ratio'):
        n=num(r[k])
        if r[k] is not None and (n is None or n<0 or (k.endswith('ratio') and n>1)):
            issues.append(k+'值異常')
    a=num(r['awarded_consolation'])
    b=extract_awarded_consolation(c)
    status='未重現' if b is None else '一致' if a==b else '不同'
    if a is None or a<=0:
        if b: issues.append('新抓到正額待核')
        else: exclude.append('無正額紀錄')
        status='新候選' if b else '無正額'
    else:
        if num(r['injury_level']) not in (1,2,3,4): issues.append('傷勢零或未知')
        if status!='一致': issues.append('慰撫金'+status)
        if a>=1000000: issues.append('高額抽查')
        total=num(r['awarded_amount'])
        if total is None or a>total: issues.append('核對總額及扣抵')
        claim=num(r['claim_consolation'])
        if claim and a>claim: issues.append('高於請求')
    # 排除僅限正額模型。保留所有旗標，不修改來源。
    return ('EXCLUDE' if exclude else 'REVIEW' if issues else 'PASS'), b, status, exclude+issues

def run(src, root):
    with duckdb.connect(':memory:') as db:
        rel=db.read_parquet(str(src))
        missing=set(FIELDS)-set(rel.columns)
        if missing: raise ValueError('缺欄位 '+str(sorted(missing)))
        rows=[dict(zip(FIELDS,row)) for row in rel.project(','.join(FIELDS)).fetchall()]
    ids, texts=Counter(), Counter()
    pairs=[keys(r) for r in rows]
    for j,h in pairs:
        if j: ids[j]+=1
        if h: texts[h]+=1
    output=root/datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    output.mkdir(parents=True)
    groups={s:[] for s in ['PASS','REVIEW','EXCLUDE']}
    counts=Counter()
    matches=Counter()
    for i,(r,(j,h)) in enumerate(zip(rows,pairs),1):
        s,b,state,flags=check(r,ids[j]>1,texts[h]>1)
        a=num(r['awarded_consolation'])
        if a and a>0: matches[state]+=1
        counts.update(flags)
        safe_j="'"+j if j.startswith(('=','+','-','@')) else j
        groups[s].append([i,safe_j,s,a,b,state,num(r['injury_level']),h[:16] if texts[h]>1 else '', '；'.join(flags)])
    for s,name in zip(groups,['passed','review','excluded']):
        with (output/(name+'.csv')).open('x',encoding='utf-8-sig',newline='') as stream:
            w=csv.writer(stream)
            w.writerow(HEADER)
            w.writerows(groups[s])
    lines=[f'總列數 {len(rows)}',f'原正額紀錄 {sum(matches.values())}',*[f'正額{k} {matches[k]}' for k in ('一致','不同','未重現')],*[f'{k} {len(v)}' for k,v in groups.items()],f'距 2000 筆候選尚差 {max(0,2000-len(groups["PASS"]))}']
    info='PASS 是待抽驗的正額候選。REVIEW 需人工核對。EXCLUDE 僅排除於本次正額初篩，仍可用於其他任務。比對一致不保證標註正確。高額抽查門檻為 100 萬元。'
    report='<meta charset="utf-8"><title>慰撫金初篩</title><style>body{max-width:740px;margin:4em auto;font:18px/1.7 sans-serif;color:#183650}li{border-bottom:1px solid #dde}</style><h1>慰撫金樣本初篩</h1>'+info+'<ul>'+''.join('<li>'+x+'</li>' for x in lines)+'</ul><h2>全體旗標（可重疊）</h2>'+''.join(f'<li>{escape(k)}　{v}</li>' for k,v in counts.most_common())
    (output/'report.html').write_text(report,encoding='utf8')
    print(*lines,output,sep='\n')
    return output

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source',nargs='?',type=Path,default=Path('data/processed/cases.parquet'))
    p.add_argument('--out',type=Path,default=Path('data/quality'))
    args=p.parse_args()
    run(args.source,args.out)
