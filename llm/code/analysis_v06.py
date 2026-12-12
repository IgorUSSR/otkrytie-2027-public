"""09: actual expert scores only; additional dimensions separate, technical contrasts descriptive."""
from pathlib import Path
import csv,json
import experiment as e
import downstream as d
import run_one as r
STYLE=['medical_language_0_2','information_density_0_2','complex_interpretation_0_2','final_conclusion_0_2']
def read_csv(p):
    with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write_csv(p,rows):
    if not rows:raise ValueError('Нет строк')
    with Path(p).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def style_analysis(scores,mapping,core_scores,manifest,out):
    m=e.read(mapping);p=e.read(manifest)
    if m.get('mock') is not False or m.get('series_mode')!='pilot' or m.get('kb_sha256')!=e.KB_CANDIDATE_SHA:raise ValueError('Чужая серия')
    if p.get('origin') not in ('ai_preliminary','human_preliminary') or p.get('medical_expertise') is not False or p.get('series_mode')!='pilot':raise ValueError('Не подтверждено происхождение')
    for key,path in [('style_scores_sha256',scores),('mapping_sha256',mapping),('scores_sha256',core_scores)]:
        if p.get(key)!=e.file_sha(path):raise ValueError('Изменён вход: '+key)
    codes={x['code']:x for x in m['mapping']};expected={(x['expert_id'].strip(),x['code']) for x in read_csv(core_scores)};data={};decoded=[]
    for x in read_csv(scores):
        code=x['code'];expert=x['expert_id'].strip();key=(expert,code)
        if not expert or key not in expected or key in data or x['recording_id']!=codes[code]['recording_id']:raise ValueError('Некорректная дополнительная оценка')
        vals={k:int(x[k]) for k in STYLE}
        if any(not 0<=v<=2 for v in vals.values()):raise ValueError('Баллы вне 0–2')
        data[key]=vals;decoded.append({**codes[code],'expert_id':expert,**vals,'comment':x['comment']})
    if set(data)!=expected or not expected:raise ValueError('Неполная форма')
    diffs=[]
    for expert in sorted({k[0] for k in expected}):
        for rid in e.SOURCE:
            for model in e.MODELS:
                c={x['condition']:x['code'] for x in codes.values() if x['recording_id']==rid and x['model_key']==model}
                a,b=(data[expert,c[k]] for k in ('without_mbz','with_mbz'));diffs.append(dict(expert_id=expert,recording_id=rid,model_key=model,**{k+'_delta':b[k]-a[k] for k in STYLE}))
    out=Path(out);out.mkdir(parents=True,exist_ok=False);write_csv(out/'style_decoded.csv',decoded);write_csv(out/'style_paired_differences.csv',diffs);e.dump(out/'provenance.json',p);return diffs
def technical_comparison(old,new,out):
    keys=lambda x:(x['model_key'],x['recording_id'],x['condition']);a,b=({keys(x):x for x in read_csv(p)} for p in (old,new))
    expected={(m,rid,c) for m in e.MODELS for rid in e.SOURCE for c in ('without_mbz','with_mbz')}
    if set(a)!=expected or set(b)!=expected or len(read_csv(old))!=8 or len(read_csv(new))!=8:raise ValueError('Ожидаются 8 фактических строк каждой серии')
    metrics=['input_tokens','output_tokens','word_count','seconds','vram_peak','vram_reserved_peak']
    rows=[]
    for key in sorted(expected):
        x,y=a[key],b[key];row=dict(model_key=key[0],recording_id=key[1],condition=key[2])
        for metric in metrics:
            oldv,newv=float(x[metric]),float(y[metric]);row.update({metric+'_v05':oldv,metric+'_v0610':newv,metric+'_delta':newv-oldv})
        rows.append(row)
    out=Path(out);out.mkdir(parents=True,exist_ok=False);write_csv(out/'technical_v05_v0610.csv',rows);e.dump(out/'scope.json',{'old_sha256':e.file_sha(old),'new_sha256':e.file_sha(new),'scope':'Только техническое описательное сравнение; не научная оценка. Изменены промпт, МБЗ и уточнены метаданные регистрации; эффекты между версиями не разделены.'});return rows
