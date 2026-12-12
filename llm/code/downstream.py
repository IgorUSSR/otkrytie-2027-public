"""08: blinded expert documents; 09: descriptive paired analysis. No invented evaluations."""
from pathlib import Path
import csv,json,random,secrets,re
import quality_audit as qa
from experiment import SOURCE,MODELS,payload,read,dump,sha,HEADINGS,protocol_hash,payload_hash,verify_release,verify_pilot_release,pairs,file_sha
CRITERIA=['factual_accuracy','scientific_reasoning','coverage','limitations']
GROUPS=['pulse_rate_and_rhythm','PRV','waveform_morphology','relative_optical_amplitude']

def load_series(root,kb_path,decision_path,allow_mock=False,series_mode="main"):
    if series_mode not in ("main","pilot"):raise ValueError("Неизвестный режим серии")
    root=Path(root);kb=Path(kb_path).read_bytes().decode('utf-8');ks=sha(kb.encode());expected={(r,c):sha(p.encode()) for r,c,p in pairs(kb)};allrows=[]
    if not allow_mock:
        (verify_pilot_release if series_mode=="pilot" else verify_release)(read(decision_path),ks)
    for key,(mid,rev) in MODELS.items():
        d=root/key;rows=read(d/'results.json')
        if len(rows)!=4 or {(r['recording_id'],r['condition']) for r in rows}!=set(expected):raise ValueError('Неполная серия '+key)
        for r in rows:
            if r['model_key']!=key or r['model_id']!=mid or r['revision']!=rev or r['status']!='ok' or r['mock'] is not allow_mock or r['run_mode']!=('mock' if allow_mock else series_mode):raise ValueError('Непринятый ответ')
            if r['prompt_sha256']!=expected[(r['recording_id'],r['condition'])] or r['kb_sha256']!=(ks if r['condition']=='with_mbz' else None):raise ValueError('Непарный вход')
            if not r['answer'].strip() or sha(r['answer'].encode())!=r['answer_sha256'] or r['ended_eos'] is not True or r['hit_limit'] is not False or r['headings_ok'] is not True:raise ValueError('Ответ повреждён/не завершён')
            name=r['recording_id']+'_'+r['condition'];p=d/(name+'_answer.txt')
            if p.read_bytes()!=r['answer'].encode():raise ValueError('Сырой текст отличается')
            if (d/(name+'_prompt.txt')).read_bytes()!=next(t.encode() for rid,c,t in pairs(kb) if rid==r['recording_id'] and c==r['condition']):raise ValueError('Сырой запрос отличается')
            allrows.append(r)
    return allrows

def expert_materials(series_root,out,kb_path,decision_path=None,allow_mock=False,seed=None,series_mode="main"):
    from docx import Document
    from docx.shared import Pt,Cm
    rows=load_series(series_root,kb_path,decision_path,allow_mock,series_mode);out=Path(out);out.mkdir(parents=True,exist_ok=False);priv=out/'PRIVATE_DO_NOT_SHARE';pub=out/'EXPERT_ONLY';priv.mkdir();pub.mkdir()
    seed=seed if seed is not None else secrets.randbits(64);rng=random.Random(seed);mapping=[];score=[];claim=[];group_rows=[]
    for rid in SOURCE:
        d=Document();d.core_properties.author='';d.core_properties.title='Материалы экспертной оценки';sect=d.sections[0];sect.top_margin=sect.bottom_margin=Cm(2);sect.left_margin=sect.right_margin=Cm(2.2);style=d.styles['Normal'];style.font.name='Arial';style.font.size=Pt(11)
        d.add_heading('Экспертная оценка: запись '+rid,0)
        if allow_mock:d.add_paragraph('ТЕСТОВЫЙ МАКЕТ. Ответы заглушки, не результаты моделей.')
        elif series_mode=='pilot':d.add_paragraph('ПРЕДВАРИТЕЛЬНАЯ ИССЛЕДОВАТЕЛЬСКАЯ СЕРИЯ. Не является врачебной экспертизой или диагностикой.')
        d.add_paragraph('Перед чтением заключений зафиксируйте допустимые наблюдения и ограничения по данным. Оценивайте текст, а не здоровье участника. Источник колебаний принят условно, внешнего эталона нет. Не пытайтесь определить модель или режим.')
        inp=payload(rid);d.add_paragraph(f"Принятые блоки (нумерация с 0): {inp['принятые_блоки_по_10с']}; пригодные PPI: {inp['пригодные_PPI']}; опора: {inp['длительность_опоры_PPI_с']} с; циклы: {inp['пригодные_циклы']}.")
        for group,fs in inp['группы'].items():
            d.add_heading(dict(zip(GROUPS,['Частота и ритм','PRV','Морфология','Оптическая амплитуда']))[group],2)
            for x in fs:d.add_paragraph(f"{x['признак']}: {x['значение'] if x['значение'] is not None else 'недоступно'} {x['единица']}. Диапазон методов: {x['диапазон_методов']}. {x['статус']}. {x['ограничение']}")
        d.add_paragraph(f'Принято блоков: {inp["принято_блоков"]}/{inp["всего_блоков"]}; смежные разности: {inp["смежные_разности_PPI"]}; покрытие: {inp["покрытие_проц"]}%. Условия регистрации приведены ниже.');d.add_paragraph(json.dumps(inp['условия'],ensure_ascii=False));d.add_heading('Предварительное мнение эксперта',2);d.add_paragraph('Допустимые наблюдения, основания и ограничения: ________________________________________')
        subset=[r for r in rows if r['recording_id']==rid];rng.shuffle(subset)
        for i,r in enumerate(subset,1):
            code=f'{rid}-X{i}';d.add_page_break();d.add_heading('Заключение '+code,1)
            # Preserve the raw answer; possible self-identification or KB IDs may compromise blinding.
            for para in r['answer'].split('\n'):d.add_paragraph(para)
            d.add_paragraph(qa.DISCLAIMER);d.add_paragraph('Оценки и комментарии внесите в отдельную форму.');leak=bool(qa.audit(r['answer'],rid)['possible_blinding_leak'])
            mapping.append({'code':code,'recording_id':rid,'model_key':r['model_key'],'condition':r['condition'],'answer_sha256':r['answer_sha256'],'possible_blinding_leak':leak})
            score.append({'code':code,'recording_id':rid,'expert_id':'',**{k:'' for k in CRITERIA},'critical_error_count':'','comment':''})
            for g in GROUPS:group_rows.append({'code':code,'recording_id':rid,'group':g,'expert_id':'','scientific_reasoning_0_2':'','comment':''})
            claim.append({'code':code,'expert_id':'','claim_quote':'','group':'','basis_1_2_3':'','factual_error_0_1':'','comment':''})
        d.save(pub/f'{rid}_expert.docx')
    def table(name,data):
        with (pub/name).open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    table('expert_scores.csv',score);table('group_scores.csv',group_rows);table('claims.csv',claim)
    from experiment import ROOT
    (pub/'rubric.md').write_bytes((ROOT/'rubric.md').read_bytes())
    dump(priv/'mapping.json',{'mock':allow_mock,'series_mode':'mock' if allow_mock else series_mode,'kb_sha256':file_sha(kb_path),'seed':seed,'mapping':mapping});return out

def analyze(scores_path,mapping_path,out,allow_mock=False,group_scores_path=None,series_mode="main",evaluation_manifest_path=None):
    d=read(mapping_path)
    if d['mock'] is not allow_mock or d.get('series_mode','mock' if allow_mock else 'main')!=('mock' if allow_mock else series_mode):raise ValueError('Несоответствие режима')
    if series_mode not in ('main','pilot'):raise ValueError('Неизвестный режим')
    provenance={'origin':'mock' if allow_mock else 'human_expert','series_mode':'mock' if allow_mock else series_mode}
    if not allow_mock and series_mode=='pilot':
        if evaluation_manifest_path is None:raise ValueError('Укажите происхождение предварительных оценок')
        e=read(evaluation_manifest_path)
        if e.get('origin') not in ('ai_preliminary','human_preliminary') or e.get('medical_expertise') is not False or e.get('series_mode')!='pilot':raise ValueError('Некорректное происхождение предварительных оценок')
        if any(not isinstance(e.get(k),str) or not e[k].strip() for k in ('evaluator_id','evaluation_date','evaluation_document')):raise ValueError('Недостаточные сведения об оценке')
        if e.get('scores_sha256')!=file_sha(scores_path) or e.get('mapping_sha256')!=file_sha(mapping_path) or e.get('group_scores_sha256')!=(file_sha(group_scores_path) if group_scores_path else None):raise ValueError('Оценки или ключ изменились')
        provenance=e
    if not allow_mock and series_mode=='pilot':
        from experiment import KB_CANDIDATE_SHA
        if d.get('kb_sha256')!=KB_CANDIDATE_SHA:raise ValueError('Ключ другой версии МБЗ')
    mapping={r['code']:r for r in d['mapping']}; rows=[];seen=set()
    with Path(scores_path).open(encoding='utf-8-sig',newline='') as f:
        for r in csv.DictReader(f):
            key=(r['expert_id'].strip(),r['code']);
            if not key[0] or key in seen or r['code'] not in mapping:raise ValueError('Неполная/дублированная оценка')
            seen.add(key);m=mapping[r['code']];
            if r['recording_id']!=m['recording_id']:raise ValueError('Неверная запись')
            vals={k:int(r[k]) for k in CRITERIA};err=int(r['critical_error_count']);
            if any(not 0<=v<=2 for v in vals.values()) or err<0:raise ValueError('Недопустимый балл')
            rows.append({**m,'expert_id':key[0],**vals,'total_0_8':sum(vals.values()),'critical_error_count':err,'comment':r['comment']})
    output=[]
    for expert in sorted({r['expert_id'] for r in rows}):
        for rid in SOURCE:
            subset=[r for r in rows if r['expert_id']==expert and r['recording_id']==rid];lookup={(r['model_key'],r['condition']):r for r in subset}
            if len(lookup)!=4:raise ValueError('Неполная пара экспертных оценок')
            for model in MODELS:
                x,y=lookup[(model,'without_mbz')],lookup[(model,'with_mbz')];output.append({'expert_id':expert,'recording_id':rid,'model_key':model,**{k+'_delta':y[k]-x[k] for k in CRITERIA+['total_0_8','critical_error_count']}})
    if not output:raise ValueError('Нет оценок')
    out=Path(out);out.mkdir(parents=True,exist_ok=False);dump(out/'decoded_scores.json',rows);dump(out/'paired_differences.json',output);dump(out/'evaluation_provenance.json',provenance)
    with (out/'paired_differences.csv').open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=list(output[0]));w.writeheader();w.writerows(output)
    contrasts=[]
    for expert in sorted({r['expert_id'] for r in rows}):
        for rid in SOURCE:
            q={(r['model_key'],r['condition']):r for r in rows if r['expert_id']==expert and r['recording_id']==rid}
            for cond in ('without_mbz','with_mbz'):
                contrasts.append(dict(expert_id=expert,recording_id=rid,contrast='gemma_minus_qwen',condition=cond,**{k:q['gemma',cond][k]-q['qwen',cond][k] for k in CRITERIA+['total_0_8','critical_error_count']}))
            contrasts.append(dict(expert_id=expert,recording_id=rid,contrast='gemma_mbz_effect_minus_qwen_mbz_effect',condition='paired',**{k:(q['gemma','with_mbz'][k]-q['gemma','without_mbz'][k])-(q['qwen','with_mbz'][k]-q['qwen','without_mbz'][k]) for k in CRITERIA+['total_0_8','critical_error_count']}))
    def write_csv(name,data):
        with (out/name).open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    write_csv('model_contrasts.csv',contrasts)
    if group_scores_path is not None:
        group={}
        with Path(group_scores_path).open(encoding='utf-8-sig',newline='') as f:
            for r in csv.DictReader(f):
                m=mapping[r['code']];key=(r['expert_id'].strip(),m['recording_id'],m['model_key'],m['condition'],r['group']);score=int(r['scientific_reasoning_0_2'])
                if (r['expert_id'].strip(),r['code']) not in seen or r['recording_id']!=m['recording_id'] or key in group or r['group'] not in GROUPS or not 0<=score<=2:raise ValueError('Некорректная групповая оценка')
                group[key]=score
        gr=[]
        for r in output:
            key=(r['expert_id'],r['recording_id'],r['model_key'])
            for g in GROUPS:
                if key+('without_mbz',g) not in group or key+('with_mbz',g) not in group:raise ValueError('Неполная групповая пара')
                gr.append(dict(expert_id=key[0],recording_id=key[1],model_key=key[2],group=g,delta=group[key+('with_mbz',g)]-group[key+('without_mbz',g)]))
        write_csv('group_differences.csv',gr)
    return output


def pilot_summary(series_root,out,kb_path,decision_path):
    """Техническая сводка только по восьми фактическим pilot-ответам. Баллы не создаются."""
    rows=load_series(series_root,kb_path,decision_path,series_mode='pilot')
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    fields=['recording_id','model_key','condition','input_tokens','output_tokens','ended_eos','hit_limit','seconds','vram_peak','vram_reserved_peak','headings_ok','answer_sha256']
    summary=[{k:r[k] for k in fields} for r in rows]
    with (out/'technical_summary.csv').open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(summary)
    dump(out/'status.json',{'series_mode':'pilot','real_answers':len(rows),'technical_summary':'complete','scientific_scores':'awaiting_actual_preliminary_evaluation','medical_expertise':False})
    return summary
