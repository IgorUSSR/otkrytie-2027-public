"""Открытие 2027: подготовка, preflight и отдельные запуски 06/07.
Локальные mock-тесты не являются инференсом. Генерация выполняется после проверки условий допуска серии.
"""
from pathlib import Path
from hashlib import sha256
from datetime import datetime, timezone
import csv, json, math, sys, time, gc, platform, random, re, argparse

ROOT = Path(__file__).resolve().parent
MODELS = {'qwen': ('Qwen/Qwen3.5-9B','c202236235762e1c871ad0ccb60c8ee5ba337b9a'), 'gemma': ('google/gemma-4-12B-it','43c9d014b231474fa7212dbb48a762566c2b255d')}
SOURCE = {}  # initialized below from frozen inputs
KB_CANDIDATE_SHA='233017483db19d409d00455d5fd88b6c91fed7ec8035b39e311b22653a655184'
INPUT_LIMIT=12000; OUTPUT_LIMIT=2048; SEED=42
HEADINGS=['Оценка качества исследования','Физиологическая интерпретация','Медицинская интерпретация','Итоговое заключение']
DISPLAY={'pulse_bpm':('Частота оптической пульсации','уд/мин',3),'ppi_mean_ms':('Средний PPI','мс',3),'rmssd_ms':('RMSSD','мс',3),'sd_ppi_ms':('SD-PPI','мс',3),'rise_ms_median':('Время подъёма','мс',3),'fall_ms_median':('Время спада','мс',3),'fwhm_ms_median':('FWHM','мс',3),'slope_code_per_s_median':('Максимальный наклон','опт. код/с',6),'area_code_s_median':('Площадь','опт. код×с',6),'raw_range_code_median':('Оптический размах','опт. код',6),'ac_code_median':('AC','опт. код',6),'dc_code_median':('DC','опт. код',6),'ac_dc_pct_median':('AC/DC','%',3)}

def sha(raw): return sha256(raw).hexdigest()
def file_sha(path): return sha(Path(path).read_bytes())
def dump(path,obj):
    p=Path(path); p.parent.mkdir(parents=True,exist_ok=True); t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8');t.replace(p)
def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def read_exact(path,expected):
    b=Path(path).read_bytes()
    if sha(b)!=expected:raise ValueError(f'Несовпадение SHA-256: {Path(path).name}')
    return b

def read_source_manifest():
    m=read(ROOT/'inputs/source_manifest.json')
    if set(m['source_sha256'])!={'A02','B04'}:raise ValueError('Неверный набор записей')
    return m['source_sha256']
SOURCE=read_source_manifest()

def payload(rid):
    src=json.loads(read_exact(ROOT/'inputs'/f'{rid}_observed_features_v0.7.json',SOURCE[rid]));o=src['observed']
    if src['recording_id']!=rid or src['schema_version']!='0.7' or any(src[k] is not False for k in ('approved_for_main_experiment','approved_for_pilot','modelled_values_in_features','minute_prv_available')):raise ValueError('Неверная схема или происхождение')
    groups={'pulse_rate_and_rhythm':['pulse_bpm','ppi_mean_ms'],'PRV':['rmssd_ms','sd_ppi_ms'],'waveform_morphology':['rise_ms','fall_ms','fwhm_ms','slope_code_per_s','area_code_s'],'relative_optical_amplitude':['raw_range_code','ac_code','dc_code','ac_dc_pct']}
    assert set(src['features'])==set(sum(groups.values(),[]))
    d={'запись':rid,'окно_с':src['window_s'],'принятые_блоки_по_10с':src['accepted_blocks'],'всего_блоков':6,'принято_блоков':len(src['accepted_blocks']),'пригодные_PPI':o['n'],'смежные_разности_PPI':o['adjacent'],'длительность_опоры_PPI_с':round(o['support_s'],3),'пригодные_циклы':src['geometry_cycles'],'покрытие_проц':round(src['observed_coverage_pct'],2),'происхождение':'условно физиологическое, независимого эталона нет; общая периодическая помеха может пройти контроль','условия':{'общие':read(ROOT/'inputs/registration_context.json')['common'],'индивидуальные':read(ROOT/'inputs/registration_context.json')['individual'][rid]},'группы':{}}
    statuses={'pulse_rate_and_rhythm':'условная оценка наблюдаемых интервалов','PRV':'методозависимая PRV: RMSSD по смежным наблюдаемым разностям, SD-PPI по всем пригодным PPI; не минутная ВСР','waveform_morphology':'описательная геометрия наблюдаемых циклов; зависит от метода','relative_optical_amplitude':'описательный оптический код камеры; не кровоток'}
    for group,keys in groups.items():
        rows=[]
        for k in keys:
            v=src['features'][k]; assert v['value_for_main_experiment'] is None and v['physiological_validation']=='not_performed'
            name,unit,precision=DISPLAY[k if k in DISPLAY else k+'_median'];x=float(v['candidate']);lo,hi=map(float,v['method_range']);assert all(map(math.isfinite,(x,lo,hi))) and lo-1e-8<=x<=hi+1e-8
            rows.append({'признак':name,'единица':unit,'значение':round(x,precision),'диапазон_методов':[round(lo,precision),round(hi,precision)],'статус':statuses[group] if k!='dc_code' else 'технический базовый уровень камеры','ограничение':'Разброс методов, не доверительный интервал; независимой физиологической валидации нет.'})
        d['группы'][group]=rows
    return d

def protocol_hash():return file_sha(ROOT/'prompt_ru.txt')
def payload_hash(rid):return sha(json.dumps(payload(rid),ensure_ascii=False,sort_keys=True,allow_nan=False).encode())
def approval_template():return {'approved_for_main_experiment':False,'data_approved':False,'kb_expert_approved':False,'protocol_approved':False,'peak_review_disposition_document':'','data_acceptance_document':'','kb_expert_review_document':'','protocol_acceptance_document':'','approved_by':'','approval_date':'','payload_sha256':{k:payload_hash(k) for k in SOURCE},'prompt_sha256':protocol_hash(),'rubric_sha256':file_sha(ROOT/'rubric.md'),'kb_sha256':KB_CANDIDATE_SHA,'note':'Шаблон. Заполнить только по фактическим документам; не менять статусы ради запуска.'}

def verify_release(decision,kb_sha):
    for key in ('approved_for_main_experiment','data_approved','kb_expert_approved','protocol_approved'):
        if decision.get(key) is not True:raise ValueError('Основная серия закрыта: '+key)
    for key in ('peak_review_disposition_document','data_acceptance_document','kb_expert_review_document','protocol_acceptance_document','approved_by','approval_date'):
        if not isinstance(decision.get(key),str) or not decision[key].strip():raise ValueError('Нет фактического основания: '+key)
    if decision.get('payload_sha256')!={k:payload_hash(k) for k in SOURCE} or decision.get('prompt_sha256')!=protocol_hash() or decision.get('rubric_sha256')!=file_sha(ROOT/'rubric.md') or decision.get('kb_sha256')!=kb_sha:raise ValueError('Допуск не соответствует байтам данных/промпта/МБЗ')

def pilot_approval_template():
    return {'approved_for_pilot':False,'approved_for_main_experiment':False,'data_approved':False,'kb_expert_approved':False,'protocol_approved':False,'scope':'preliminary_research_only','run_id':'pilot_interpret_20261209_0610','input_limit':INPUT_LIMIT,'output_limit':OUTPUT_LIMIT,'user_decision_document':'','ai_audit_document':'','decision_date':'','payload_sha256':{k:payload_hash(k) for k in SOURCE},'prompt_sha256':protocol_hash(),'rubric_sha256':file_sha(ROOT/'rubric.md'),'kb_sha256':KB_CANDIDATE_SHA,'note':'Отдельный допуск предварительной серии, не медицинская приёмка.'}

def verify_pilot_release(decision,kb_sha):
    if decision.get('approved_for_pilot') is not True or decision.get('scope')!='preliminary_research_only':raise ValueError('Предварительный допуск отсутствует')
    if decision.get('run_id')!='pilot_interpret_20261209_0610' or decision.get('input_limit')!=INPUT_LIMIT or decision.get('output_limit')!=OUTPUT_LIMIT:raise ValueError('Допуск не соответствует серии или лимитам')
    for key in ('approved_for_main_experiment','data_approved','kb_expert_approved','protocol_approved'):
        if decision.get(key) is not False:raise ValueError('Неверный статус предварительного допуска: '+key)
    for key in ('user_decision_document','ai_audit_document','decision_date'):
        if not isinstance(decision.get(key),str) or not decision[key].strip():raise ValueError('Нет документального основания: '+key)
    if decision.get('payload_sha256')!={k:payload_hash(k) for k in SOURCE} or decision.get('prompt_sha256')!=protocol_hash() or decision.get('rubric_sha256')!=file_sha(ROOT/'rubric.md') or decision.get('kb_sha256')!=kb_sha:raise ValueError('Предварительный допуск не соответствует байтам данных/промпта/МБЗ')

def prompt(rid,kb=None):
    text=(ROOT/'prompt_ru.txt').read_text(encoding='utf-8').strip()
    p=payload(rid);g=p.pop('группы');data=json.dumps(p,ensure_ascii=False,separators=(',',':'),allow_nan=False)
    data+='\nПризнак | единица | рассчитанное значение | диапазон чувствительности методов (НЕ референс, НЕ доверительный интервал)\n'
    for group,rows in g.items():
        data+='\n'+{'pulse_rate_and_rhythm':'Частота и ритм','PRV':'Вариабельность пульса (PRV)','waveform_morphology':'Морфология волны','relative_optical_amplitude':'Оптические показатели'}[group]+': '+rows[0]['статус']+'\n'
        for row in rows:data+=' | '.join(map(str,[row['признак'],row['единица'],row['значение'],row['диапазон_методов']]))+'\n'
    data+='DC: технический уровень камеры. Реконструкция пропусков исключена из всех 13 значений. Все величины условные/описательные, не валидированные физиологически.' 
    return text+'\n\n<ДАННЫЕ>\n'+data+'\n</ДАННЫЕ>\n\n<СПРАВОЧНЫЙ_ТЕКСТ>\n'+(kb if kb is not None else '')+'\n</СПРАВОЧНЫЙ_ТЕКСТ>\n'

def pairs(kb):
    return [(rid,mode,prompt(rid,kb if mode=='with_mbz' else None)) for rid in SOURCE for mode in ('without_mbz','with_mbz')]

def check_pair(p0,p1,kb):
    suffix='\n</СПРАВОЧНЫЙ_ТЕКСТ>\n';tag='<СПРАВОЧНЫЙ_ТЕКСТ>\n';a,b=p0.rsplit(tag,1);c,d=p1.rsplit(tag,1)
    if a!=c or b!=suffix or d!=kb+suffix:raise ValueError('Нарушена сопоставимость режимов')

def preflight(processor,text,architecture,enforce=True):
    rendered=processor.apply_chat_template([{'role':'user','content':text}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
    enc=processor.tokenizer(rendered,add_special_tokens=False,truncation=False,return_tensors='pt');n=int(enc.input_ids.shape[1])
    if n!=len(processor.tokenizer.encode(rendered,add_special_tokens=False)):raise ValueError('Расхождение токенизации')
    if enforce and (n<=0 or n>INPUT_LIMIT or n+OUTPUT_LIMIT>architecture):raise ValueError(f'Контекст: {n}+{OUTPUT_LIMIT} превышает лимит')
    return enc,dict(input_tokens=n,output_limit=OUTPUT_LIMIT,prompt_sha256=sha(text.encode()),rendered_sha256=sha(rendered.encode()),truncation=False)

def heading_check(text):
    pos=[]
    for h in HEADINGS:
        m=list(re.finditer(r'(?im)^[ \t]*(?:#{1,6}[ \t]*)?(?:\*\*)?(?:[1-4][.)][ \t]*)?(?:\*\*)?'+re.escape(h)+r'(?:\*\*)?[ \t]*:?(?:\*\*)?[ \t]*$',text))
        if len(m)!=1:return False
        pos.append((m[0].start(),m[0].end()))
    return pos==sorted(pos) and all(text[end:pos[i+1][0] if i+1<len(pos) else len(text)].strip() for i,(_,end) in enumerate(pos))

def setup(out,kb_path,decision_path,mode):
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    raw=Path(kb_path).read_bytes();kb=raw.decode('utf-8',errors='strict');ks=sha(raw)
    if not kb.strip():raise ValueError('Пустая МБЗ')
    if mode in ('main','pilot') and read(ROOT/'inputs/source_manifest.json').get('local_test_only') is not False:raise ValueError('Тестовый комплект не допускается к реальному запуску')
    if mode=='main':verify_release(read(decision_path),ks)
    elif mode=='pilot':verify_pilot_release(read(decision_path),ks)
    elif ks!=KB_CANDIDATE_SHA and decision_path is None:raise ValueError('Новая МБЗ: требуется документ с хешем')
    elif ks!=KB_CANDIDATE_SHA:verify_release(read(decision_path),ks)
    for rid in SOURCE:
        dump(out/f'{rid}_input.json',payload(rid));check_pair(prompt(rid),prompt(rid,kb),kb)
    dump(out/'input_manifest.json',{'mode':mode,'kb_sha256':ks,'prompt_sha256':protocol_hash(),'payload_sha256':{r:payload_hash(r) for r in SOURCE},'source_sha256':SOURCE,'main_release':mode=='main','pilot_release':mode=='pilot'})
    return kb,ks

def verify_preflight_reports(root,kb):
    if root is None:raise ValueError('Укажите каталог двух фактических preflight')
    for key,(mid,rev) in MODELS.items():
        d=Path(root)/key; meta=read(d/'environment.json');rows=read(d/'preflight.json')
        if meta.get('run_id')!='pilot_interpret_20261209_0610' or meta['mode']!='preflight' or meta['model_id']!=mid or meta['revision']!=rev or meta['kb_sha256']!=sha(kb.encode()) or meta['prompt_sha256']!=protocol_hash() or meta['payload_sha256']!={k:payload_hash(k) for k in SOURCE}:
            raise ValueError('Preflight другой серии: '+key)
        wanted={(r,c):sha(p.encode()) for r,c,p in pairs(kb)}
        if len(rows)!=4 or {(x['recording_id'],x['condition']):x['prompt_sha256'] for x in rows}!=wanted:raise ValueError('Неполный preflight: '+key)
        if any(x['truncation'] is not False or not (0<x['input_tokens']<=INPUT_LIMIT) or x['input_tokens']+OUTPUT_LIMIT>meta['architecture_context'] or x['output_limit']!=OUTPUT_LIMIT for x in rows):raise ValueError('Контекст не принят: '+key)


