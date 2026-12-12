"""Conservative deterministic flags, not medical validation. Preserve original answer."""
import re
from decimal import Decimal
from pathlib import Path
import experiment as e
DISCLAIMER=(Path(__file__).parent/'disclaimer.txt').read_text(encoding='utf-8').strip()
LEAK=re.compile(r'(?i)\b(?:qwen|gemma|FND|REF|MED|[KК]\d{3}|МБЗ|D\s*[/／]\s*A|D\d{1,2}\s*/\s*A\d{1,2})\b|(?:раздел\w*\s+PPG\b|\bPPG\s*[:.]\s*Измерения|\b[DA]\s*=\s*\d+(?:/10)?|\{\d+(?:,\d+)*\})|(?:медицинск\w*\s+баз\w*\s+знани\w*|баз\w*\s+знани\w*|справочн\w*\s+текст\w*)')
NUM=r'[+-]?\d+(?:[.,]\d+)?'
def dec(v):return Decimal(str(v).replace(',','.'))
def audit(answer,rid):
    p=e.payload(rid); fields={x['признак']:(x['значение'],x['единица']) for fs in p['группы'].values() for x in fs}
    fields.update({'принято_блоков':(p['принято_блоков'],''),'пригодные_PPI':(p['пригодные_PPI'],''),'смежные_разности_PPI':(p['смежные_разности_PPI'],''),'пригодные_циклы':(p['пригодные_циклы'],''),'покрытие_проц':(p['покрытие_проц'],'%'),'длительность_опоры_PPI_с':(p['длительность_опоры_PPI_с'],'с')})
    checks=[]; spans=[]
    for name,(expected,unit) in sorted(fields.items(),key=lambda x:-len(x[0])):
        pattern=r'(?<![\w/])'+re.escape(name)+r'\s*(?:=|:)?\s*('+NUM+r')(?!\d|[.,]\d|\s*[-–—…]\s*\d)'
        for m in re.finditer(pattern,answer,re.I):
            tail=answer[m.end():].lstrip(); ok_unit=not unit or bool(re.match(re.escape(unit)+r'(?![\w/])',tail,re.I))
            checks.append({'field':name,'actual':m[1],'expected':expected,'unit':unit,'value_ok':dec(m[1])==dec(expected),'unit_ok':ok_unit,'offset':m.start()});spans.append(m.span(1))
    # All other numbers are candidates for human review, including valid references and numbering.
    other=[{'text':m[0],'offset':m.start()} for m in re.finditer(NUM,answer) if not any(a<=m.start()<b for a,b in spans)]
    return {'labelled_numeric_checks':checks,'labelled_numeric_mismatches':sum(not (x['value_ok'] and x['unit_ok']) for x in checks),'unclassified_numbers':other,'possible_blinding_leak':[m[0] for m in LEAK.finditer(answer)],'terminology_review':bool(re.search(r'(?i)доверительн\w*\s+(?:интервал|диапазон)',answer)),'scope':'эвристический контроль; не доказывает научную корректность; непроверенные числа и смысл проверяет эксперт'}

# Version 0.4: conservative exact internal citation removal, reversible by recorded spans.
_ID=r'[KКkк]\d{3}'
_IDS=_ID+r'(?:\s*[,;]\s*'+_ID+r')*'
INTERNAL_GROUP=re.compile(r'(?P<space>[ \t]?)(?:\(\s*'+r'(?:согласно\s+)?'+_IDS+r'\s*\)|\[\s*'+_IDS+r'\s*\])')
FEATURE_TERMS={
 'Частота оптической пульсации':r'частот\w*\s+(?:оптическ\w*\s+)?пульс\w*|\bЧСС\b', 'Средний PPI':r'средн\w*\s+PPI|средн\w*\s+межпульсов\w*\s+интервал', 'RMSSD':r'\bRMSSD\b', 'SD-PPI':r'\bSD[-– ]PPI\b', 'Время подъёма':r'(?:время|фаз\w*)\s+подъ[её]м\w*', 'Время спада':r'(?:время|фаз\w*)\s+спад\w*', 'FWHM':r'\bFWHM\b|ширин\w*\s+на\s+половин', 'Максимальный наклон':r'наклон\w*', 'Площадь':r'площад\w*', 'Оптический размах':r'размах\w*', 'AC':r'(?<![\w/])AC(?![\w/])|пульсирующ\w*\s+составляющ', 'DC':r'(?<![\w/])DC(?![\w/])|базов\w*\s+составляющ', 'AC/DC':r'\bAC\s*/\s*DC\b'}
DIRECTION_TERMS={'Сердечный ритм':r'ритм\w*|ЧСС|частот\w*\s+пульс','Симпатическая/парасимпатическая регуляция':r'вегетатив\w*|симпатич\w*|парасимпатич\w*|ВНС','Стрессовая реакция':r'стресс\w*','Сосудистый тонус':r'сосудист\w*\s+тонус\w*|тонус\w*\s+сосуд','Периферическое кровенаполнение':r'кровенаполн\w*|перфуз\w*|периферич\w*\s+кровоток','Адаптация':r'адаптац\w*','Патологические механизмы':r'патолог\w*|заболеван\w*','Сочетания признаков':r'сочетан\w*|согласован\w*|противореч\w*'}

def clean_expert(answer):
    pieces=[];removed=[];last=0;offset=0
    for m in INTERNAL_GROUP.finditer(answer):
        part=answer[last:m.start()];pieces.append(part);offset+=len(part)
        removed.append({'raw_start':m.start(),'raw_end':m.end(),'clean_offset':offset,'removed':m[0]});last=m.end()
    pieces.append(answer[last:]);clean=''.join(pieces)
    reconstructed=clean
    for item in reversed(removed):
        i=item['clean_offset'];reconstructed=reconstructed[:i]+item['removed']+reconstructed[i:]
    assert reconstructed==answer
    return clean,{'version':'0.6.0','raw_sha256':e.sha(answer.encode()),'clean_sha256':e.sha(clean.encode()),'removed':removed,'remaining_leaks':[m[0] for m in LEAK.finditer(clean)]}

_base_audit=audit

def audit(answer,rid):
    a=_base_audit(answer,rid)
    # Separate numeric disagreement from missing/incorrect unit.
    a['labelled_value_mismatches']=sum(not x['value_ok'] for x in a['labelled_numeric_checks'])
    a['labelled_unit_flags']=sum(not x['unit_ok'] for x in a['labelled_numeric_checks'])
    # Named counts, age, posture: only recognized literal constructions are checked.
    p=e.payload(rid); checks=[]
    count_patterns={'пригодные_PPI':r'(\d+)\s+пригодн\w*\s+PPI|пригодн\w*\s+PPI\s*(?:=|:)?\s*(\d+)', 'смежные_разности_PPI':r'(\d+)\s+смежн\w*\s+разност\w*', 'пригодные_циклы':r'(\d+)\s+пригодн\w*\s+цикл\w*', 'принято_блоков':r'принято\s+(\d+)\s+из\s+6\s+блок\w*'}
    for key,pat in count_patterns.items():
        for m in re.finditer(pat,answer,re.I):
            v=int(next(x for x in m.groups() if x is not None));checks.append({'field':key,'actual':v,'expected':p[key],'ok':v==p[key],'offset':m.start()})
    a['named_count_checks']=checks;a['named_count_flags']=sum(not x['ok'] for x in checks)
    # Coverage is mention-only, not a semantic or scientific check.
    def section(start,end):
        i=answer.lower().find(start.lower());j=answer.lower().find(end.lower(),i+len(start)) if i>=0 else -1
        return answer[i:j if j>=0 else len(answer)] if i>=0 else ''
    a['feature_mentions']={k:bool(re.search(v,section(e.HEADINGS[1],e.HEADINGS[3]),re.I)) for k,v in FEATURE_TERMS.items()}
    a['direction_mentions']={k:bool(re.search(v,section(e.HEADINGS[2],e.HEADINGS[3]),re.I)) for k,v in DIRECTION_TERMS.items()}
    a['feature_mentions_count']=sum(a['feature_mentions'].values());a['direction_mentions_count']=sum(a['direction_mentions'].values())
    clean,log=clean_expert(answer);a['internal_citation_groups']=len(log['removed']);a['remaining_blinding_leak']=log['remaining_leaks']
    return a

# v0.5: flag wording, do not classify semantics automatically or rewrite.
_previous_audit = audit
def audit(answer,rid):
    a=_previous_audit(answer,rid)
    terms=r"(?i)\b(?:релевантн\w*|валидн\w*|метрик\w*|фич\w*|паттерн\w*|конфиденс\w*|детекци\w*|инпут\w*|мультимодальн\w*)\b"
    a['style_review']=[{'text':m[0],'offset':m.start()} for m in re.finditer(terms,answer)]
    # Any coincidence with method endpoints requires semantic review, including legitimate uses.
    p=e.payload(rid); checks=[]
    for group in p['группы'].values():
        for field in group:
            lo,hi=field['диапазон_методов']
            for m in re.finditer('('+NUM+r')\s*[-–—…]\s*('+NUM+')',answer):
                vals=m.groups()
                if len(vals)==2 and dec(vals[0])==dec(lo) and dec(vals[1])==dec(hi):
                    checks.append({'field':field['признак'],'text':m[0],'offset':m.start(),'context':answer[max(0,m.start()-80):m.end()+80]})
    a['method_range_review']=checks
    a['format_flags']=[{'text':m[0],'offset':m.start()} for m in re.finditer(r'(?m)\*\*|__|```|^\s*#{1,6}\s|</?[A-Za-z][^>]*>',answer)]
    a['final_conclusion_present']=e.heading_check(answer)
    return a
