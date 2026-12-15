"""From the repository root: python3 audit_injury.py injury_analysis.csv"""
import csv
import re
import sys
from collections import Counter
from pathlib import Path
from parsing.extract_rules import extract_features, extract_awarded_consolation

broad = re.compile("受傷|傷害|骨折|挫傷|擦傷|撕裂傷|出血|失能|死亡|昏迷|癱瘓|手術|住院|腦震盪|頸椎|脊髓|瘀青|扭傷|創傷|骨裂|斷裂")
specific = re.compile(r"重傷害|硬膜下血腫|蜘蛛網?膜下腔?出血|挫[（(]扭[）)]傷|開放性傷口|撕脫傷|外傷性聽障|肌腱斷裂|門牙撞飛|肌腱損傷|頭部外傷|膝外傷|眼球破裂|鈍擊傷|骨折|挫傷|擦傷|腦出血|頸椎損傷|腦震盪|肢體偏癱")
scope = re.compile("侵害配偶|配偶權|配偶身分|配偶關係|名譽權|妨害名譽|恐嚇取財|誹謗|誣告|毀棄損壞等犯意")
leak = re.compile("本院審酌|本院認為|應予駁回|應予准許|本院之判斷|本院認定|應酌減為|得心證之理由")
def hits(pattern, text):
    return '、'.join(dict.fromkeys(pattern.findall(text)))

def audit(rows):
    duplicates = Counter((r['facts_text'],r['court_text'],r['main_text']) for r in rows)
    for r in rows:
        f,c,m = (r[k] for k in ('facts_text','court_text','main_text'))
        cat = '案情有線索' if broad.search(f) else '僅法院理由有線索' if broad.search(c) else '兩段均未命中'
        level = extract_features(f)['injury_level']
        amount = extract_awarded_consolation(c)
        status = '未重現' if amount is None else '一致' if amount == float(r['awarded_consolation']) else '不同'
        flags = []
        if duplicates[f,c,m] > 1 and (f or c or m):
            flags.append('三段同文，查重')
        if scope.search(r['title']+f+c):
            flags.append('核對案由及事故關聯')
        if leak.search(f):
            flags.append('核對案情是否混入裁判結論')
        if len(f)<=100 or re.search('詳見附件|引用.{0,18}書狀|引用.{0,18}起訴狀',f):
            flags.append('案情短或引用附件')
        if len(c)==6000:
            flags.append('理由可能截斷')
        if float(r['awarded_consolation']) > float(r['awarded_amount']):
            flags.append('核對扣抵、比例及多人分項')
        if status!='一致':
            flags.append('覆核慰撫金句型')
        yield [r['jid'],r['title'],cat,hits(specific,f),hits(specific,c),r['injury_level'],level,
               int(float(r['awarded_consolation'])),amount,status,'；'.join(flags),'待人工核對']

if __name__ == '__main__':
    src = Path(sys.argv[1])
    with src.open(encoding='utf-8-sig',newline='') as stream:
        rows = list(csv.DictReader(stream))
    out = src.with_name('injury_review.csv')
    result = list(audit(rows))
    with out.open('x',encoding='utf-8-sig',newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['JID','案由','原關鍵字分組','案情具體詞','理由具體詞（僅供核對）','原等級','規則試算等級','原慰撫金','重跑慰撫金','重跑比較','核對提示','人工結論'])
        writer.writerows(result)
    print(out,len(result),Counter(x[2] for x in result),Counter(x[9] for x in result))
