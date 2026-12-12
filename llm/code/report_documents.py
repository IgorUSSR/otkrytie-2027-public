"""CPU document assembly from actual archived CSV and independently generated answers.
No imputation for feature calculation; no text rewriting or scientific scoring.
"""
from pathlib import Path
import csv, json, random, secrets, zipfile, re
import experiment as e
import quality_audit as qa
from downstream import CRITERIA, GROUPS, load_series


def make_graphs(out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import pandas as pd
    import numpy as np
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10})
    out=Path(out);out.mkdir(parents=True,exist_ok=True);data=e.ROOT/'plot_data';result={}
    summ=e.read(data/'geometry_summary.json')
    for rid in e.SOURCE:
        src=e.read(e.ROOT/'inputs'/f'{rid}_observed_features_v0.7.json');start,end=src['window_s']
        obs=pd.read_csv(data/f'{rid}_observed_wave.csv');mod=pd.read_csv(data/f'{rid}_modelled_wave.csv')
        assert set(obs.origin)=={'observed_consensus'} and set(mod.origin)=={'modelled_not_measured'}
        fig,ax=plt.subplots(figsize=(11,3.2),layout='constrained')
        for i,b in enumerate(range(6)):
            if b not in src['accepted_blocks']:ax.axvspan(b*10,(b+1)*10,color='#e7e7e7',alpha=.8,label='Отклонённый блок' if i==next(x for x in range(6) if x not in src['accepted_blocks']) else None)
        for i,(_,g) in enumerate(obs.groupby(['block','interval_id'],sort=False)):
            ax.plot(g.time_s-start,g.relative_optical_observed,color='#176984',lw=1,label='Обработанные наблюдаемые участки' if i==0 else None)
        for i,(_,g) in enumerate(mod.groupby('gap',sort=False)):
            ax.plot(g.time_s-start,g.relative_optical_model,color='#a35f24',ls='--',lw=.8,label='Модельное заполнение (не измерение)' if i==0 else None)
        ax.set(xlim=(0,end-start),xlabel='Время от начала окна, с',ylabel='Относительный оптический код',title=f'{rid}. Пульсовой сигнал за анализируемую минуту');ax.grid(alpha=.15);ax.legend(loc='upper right',fontsize=8,ncol=1);fig.savefig(out/f'{rid}_minute.png',dpi=180);plt.close(fig)
        a=pd.read_csv(data/f'{rid}_physical_template.csv');x=a.time_relative_s.to_numpy()*1000;y=a.trimmed_mean.to_numpy();j=int(np.argmax(y));half=y[j]/2;l=np.flatnonzero(y[:j]<half);h=np.flatnonzero(y[j+1:]<half)+j+1
        fig,ax=plt.subplots(figsize=(7.8,3.2),layout='constrained');ax.plot(x,y,color='#176984',lw=2,label='Усечённое среднее, 20% каждого хвоста');ax.scatter(x[j],y[j],color='#176984',zorder=3);ax.annotate('Пик',xy=(x[j],y[j]),xytext=(8,8),textcoords='offset points')
        if len(l) and len(h):
            def cross(k):return x[k]+(half-y[k])*(x[k+1]-x[k])/(y[k+1]-y[k])
            xl,xr=cross(l[-1]),cross(h[0]-1);w=xr-xl
            assert abs(w-summ[rid]['trimmed_template_fwhm_ms'])<1e-6
            ax.hlines(half,xl,xr,color='#a35f24',lw=2);ax.scatter([xl,xr],[half,half],color='#a35f24',s=14);ax.text((xl+xr)/2,half,f'FWHM шаблона: {w:.1f} мс',ha='center',va='bottom',fontsize=9)
        ax.set(xlabel='Время относительно пика, мс',ylabel='Оптический код без базовой линии',title=f'{rid}. Типичная форма на общей временной опоре');ax.grid(alpha=.15);ax.legend(fontsize=8,loc='lower right');fig.savefig(out/f'{rid}_template.png',dpi=180);plt.close(fig)
        # The physical template is restricted to common support, not a whole cycle.
        op=pd.read_csv(data/f'{rid}_observed_ppi.csv');mp=pd.read_csv(data/f'{rid}_modelled_ppi.csv');assert len(op)==src['observed']['n'];assert set(mp.origin)=={'modelled_not_measured'}
        fig,ax=plt.subplots(figsize=(10.5,2.7),layout='constrained');ax.scatter((op.start_s+op.end_s)/2-start,op.consensus,s=13,color='#176984',label='Наблюдаемые PPI');ax.scatter((mp.start_s+mp.end_s)/2-start,mp.ppi_ms,s=17,marker='x',color='#a35f24',label='Модельные PPI (не измерение)');ax.set(xlim=(0,end-start),xlabel='Время от начала окна, с',ylabel='PPI, мс',title=f'{rid}. Интервалы без соединения пропусков');ax.grid(alpha=.15);ax.legend(fontsize=8);fig.savefig(out/f'{rid}_ppi.png',dpi=180);plt.close(fig)
        result[rid]={k:e.file_sha(out/f'{rid}_{k}.png') for k in ('minute','template','ppi')}
    e.dump(out/'graph_manifest.json',result);return result


def doc_base(title):
    from docx import Document
    from docx.shared import Cm, Pt, RGBColor
    d=Document();d.core_properties.author='';d.core_properties.title=title
    s=d.sections[0];s.page_width=Cm(21);s.page_height=Cm(29.7);s.top_margin=s.bottom_margin=Cm(1.7);s.left_margin=s.right_margin=Cm(1.8)
    style=d.styles['Normal'];style.font.name='Arial';style.font.size=Pt(10.5);style.paragraph_format.space_after=Pt(5);style.paragraph_format.line_spacing=1.12
    for name in ('Title','Heading 1','Heading 2'):
        st=d.styles[name];st.font.name='Arial';st.font.color.rgb=RGBColor.from_string('1B4056')
    d.add_heading(title,0);d.add_paragraph('Открытие 2027 · предварительный эксперимент v0.6.10');return d


def input_page(d,rid,graphs):
    from docx.shared import Cm, Pt
    p=e.payload(rid);c=p['условия'];common=c['общие'];ind=c['индивидуальные']
    d.add_heading('Условия и качество данных',1)
    d.add_paragraph(f"Возраст: {common['возраст_лет']} лет; пол: {common['пол']}; поза: {ind['поза']}; состояние: {common['состояние']}. Метод: {common['метод']}; палец: {ind['палец']}. Окно: 60 с. Дыхание: {common['дыхание']}. {common['прочие_условия']}. ")
    d.add_paragraph(f"Принято блоков: {p['принято_блоков']}/6, индексы с 0: {p['принятые_блоки_по_10с']}; PPI: {p['пригодные_PPI']}; смежные разности: {p['смежные_разности_PPI']}; циклы: {p['пригодные_циклы']}; опора: {p['длительность_опоры_PPI_с']} с; покрытие: {p['покрытие_проц']}%. {p['происхождение']}.")
    for kind,cap in [('minute','Обработанный относительный сигнал, разрывы наблюдений и отдельное модельное заполнение.'),('template','Физический шаблон на общей опоре; не полная длительность цикла. FWHM шаблона отличается от медианы FWHM отдельных циклов.'),('ppi','Наблюдаемые и модельные интервалы. Модельные значения не участвуют в расчёте 13 признаков.')]:
        d.add_picture(str(graphs/f'{rid}_{kind}.png'),width=Cm(17.2 if kind!='template' else 15.5));d.add_paragraph(cap,style='Caption')
        if kind=='minute':
            import pandas as pd
            gaps=pd.read_csv(e.ROOT/'plot_data'/f'{rid}_gap_models.csv');longest=float(gaps.duration_s.max()) if len(gaps) else 0
            if longest>20:d.add_paragraph(f'Модельное заполнение длинного разрыва {longest:.2f} с не валидировано holdout; не использовать как наблюдение.')
    d.add_heading('Рассчитанные признаки',1)
    t=d.add_table(rows=1,cols=4);t.style='Light Shading Accent 1';heads=['Признак','Значение','Единица','Диапазон методов']
    for cell,s in zip(t.rows[0].cells,heads):cell.text=s
    for group in p['группы'].values():
        for f in group:
            cells=t.add_row().cells
            for cell,val in zip(cells,[f['признак'],str(f['значение']),f['единица'],f"{f['диапазон_методов'][0]} – {f['диапазон_методов'][1]}"]):cell.text=val
    d.add_paragraph('Диапазоны отражают чувствительность к методам обработки, не доверительные интервалы. PRV вычислена только из наблюдаемых интервалов и не является минутной ВСР NN ЭКГ. Оптические показатели описывают код камеры, не абсолютную перфузию. Независимой физиологической валидации нет.')


def add_answer(d,text):
    # Exact cleaned text, including Markdown syntax. No content rewriting.
    for line in text.split('\n'):
        h=re.sub(r'^\s*(?:#{1,6}\s*)?(?:\*\*)?(?:[1-4][.)]\s*)?','',line).strip().rstrip('*: ')
        if h in e.HEADINGS: d.add_paragraph(line,style='Heading 2')
        else:d.add_paragraph(line)
    d.add_paragraph(qa.DISCLAIMER)


def write_csv(path,data):
    with Path(path).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)


def make_documents(rows,out,graphs,*,test_only=False):
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    if len(rows)!=8 or {(r['recording_id'],r['model_key'],r['condition']) for r in rows}!={(rid,m,c) for rid in e.SOURCE for m in e.MODELS for c in ('without_mbz','with_mbz')}:raise ValueError('Неполная серия')
    if not test_only and any(r.get('mock') is not False or r.get('status')!='ok' for r in rows):raise ValueError('Непринятый ответ')
    priv=out/'PRIVATE_DO_NOT_SHARE';step1=out/'STEP1_INPUT_ONLY';step2=out/'STEP2_EXPERT_ONLY';individual=step2/'individual';clean_dir=priv/'cleaned';
    for p in (priv,step1,step2,individual,clean_dir):p.mkdir(parents=True,exist_ok=True)
    seed=secrets.randbits(64);rng=random.Random(seed);mapping=[];scores=[];groups=[];claims=[];check=[]
    for rid in e.SOURCE:
        prefix='ТЕСТОВЫЙ МАКЕТ. ' if test_only else ''
        d=doc_base(prefix+f'{rid}. Предварительное мнение');input_page(d,rid,graphs);d.add_heading('Мнение до чтения заключений',1);d.add_paragraph('Зафиксируйте допустимые наблюдения, гипотезы и ограничения. Эксперт: __________  Дата: __________');d.add_paragraph('\n'+'_'*80+'\n'*4+'_'*80);d.save(step1/f'{rid}_input_only.docx')
        d=doc_base(prefix+f'{rid}. Независимая оценка');d.add_paragraph('Предварительное мнение должно быть зафиксировано до чтения ответов. Оценивайте текст, не здоровье участницы. Не пытайтесь определить модель или режим. Укажите подозрение на раскрытие режима отдельно.');input_page(d,rid,graphs)
        subset=[r for r in rows if r['recording_id']==rid];rng.shuffle(subset)
        for i,r in enumerate(subset,1):
            code=f'{rid}-X{i}';raw=r['answer'];assert e.sha(raw.encode())==r['answer_sha256'];clean,log=qa.clean_expert(raw);(clean_dir/f'{code}_cleaned.txt').write_bytes(clean.encode());e.dump(clean_dir/f'{code}_cleanup.json',log)
            d.add_page_break();d.add_heading('Заключение '+code,1);add_answer(d,clean)
            single=doc_base(prefix+f'Исследовательское заключение {code}');input_page(single,rid,graphs);single.add_page_break();single.add_heading('Текст заключения',1);add_answer(single,clean);single.save(individual/f'{code}.docx')
            mapping.append({'code':code,'recording_id':rid,'model_key':r['model_key'],'condition':r['condition'],'answer_sha256':r['answer_sha256'],'clean_sha256':log['clean_sha256'],'possible_blinding_leak':bool(qa.audit(raw,rid)['possible_blinding_leak']),'remaining_blinding_leak':bool(log['remaining_leaks'])})
            scores.append({'code':code,'recording_id':rid,'expert_id':'',**{k:'' for k in CRITERIA},'critical_error_count':'','comment':''})
            for g in GROUPS:groups.append({'code':code,'recording_id':rid,'group':g,'expert_id':'','scientific_reasoning_0_2':'','comment':''})
            claims.append({'code':code,'expert_id':'','claim_quote':'','group':'','basis_1_2_3':'','factual_error_0_1':'','comment':''})
            for kind,terms in [('feature',qa.FEATURE_TERMS),('direction',qa.DIRECTION_TERMS)]:
                for name in terms:check.append({'code':code,'expert_id':'','kind':kind,'item':name,'review_status':'','comment':''})
        d.save(step2/f'{rid}_expert.docx')
    for name,data in [('expert_scores.csv',scores),('group_scores.csv',groups),('claims.csv',claims),('coverage_checklist.csv',check)]:write_csv(step2/name,data)
    write_csv(step2/'style_scores.csv',[{'code':m['code'],'recording_id':m['recording_id'],'expert_id':'','medical_language_0_2':'','information_density_0_2':'','complex_interpretation_0_2':'','final_conclusion_0_2':'','comment':''} for m in mapping])
    (step2/'rubric.md').write_bytes((e.ROOT/'rubric.md').read_bytes())
    (step2/'Инструкция.md').write_text('Сначала завершить и сохранить лист предварительного мнения из STEP1. Затем независимо прочесть четыре заключения каждой записи и заполнить свою копию CSV. Чек-лист: оценено / корректно неопределимо / пропуск / ошибка, с комментарием. Чек-лист не суммировать с баллами. Дополнительную форму style_scores.csv заполнить отдельно, не добавлять её к шкале 0–8. Существенные ошибки отдельно. Подозрения раскрытия режима указать до получения ключа. Не отправлять документы участницам как медицинские заключения.\n',encoding='utf-8')
    e.dump(priv/'mapping.json',{'mock':test_only,'series_mode':'mock' if test_only else 'pilot','kb_sha256':e.KB_CANDIDATE_SHA,'seed':seed,'mapping':mapping})
    # Verify exact graph bytes in all 8 individual and 4 grouped/input documents; verify answer paragraphs.
    from docx import Document
    gm=e.read(graphs/'graph_manifest.json')
    for rid in e.SOURCE:
        docs=[step1/f'{rid}_input_only.docx',step2/f'{rid}_expert.docx']+list(individual.glob(f'{rid}-*.docx'))
        assert len(docs)==6
        for f in docs:
            with zipfile.ZipFile(f) as z:imgs={e.sha(z.read(n)) for n in z.namelist() if n.startswith('word/media/')};assert imgs==set(gm[rid].values()),f
            doc=Document(f);assert any(len(t.rows)==14 for t in doc.tables),f
        for row in [m for m in mapping if m['recording_id']==rid]:
            code=row['code'];clean=(clean_dir/f'{code}_cleaned.txt').read_text();target=clean.split('\n');doc=Document(individual/f'{code}.docx');texts=[p.text for p in doc.paragraphs];assert any(texts[i:i+len(target)]==target for i in range(len(texts))),code
            texts=[p.text for p in Document(step2/f'{rid}_expert.docx').paragraphs];assert any(texts[i:i+len(target)]==target for i in range(len(texts))),code
    return out
