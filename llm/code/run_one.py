"""One-model pilot. Shared frozen input; per-case immutable checkpoint; no medical approval."""
from pathlib import Path
import hashlib, json, shutil, re, time, gc, platform, random, zipfile, sys
import experiment as e
import quality_audit as qa
ROOT=Path(__file__).resolve().parent
RUN_ID='pilot_interpret_20261209_0610'
ORDER=[('A02','without_mbz'),('A02','with_mbz'),('B04','without_mbz'),('B04','with_mbz')]
KB=ROOT/'inputs/mbz_candidate_v0.6.4.md'
DECISION=ROOT/'pilot_release_decision.json'
VERSIONS={'transformers':'5.20.0','accelerate':'1.16.0','bitsandbytes':'0.50.2'}
def require(c,msg):
    if not c:raise ValueError(msg)
def read(p):return e.read(p)
def dump(p,x):e.dump(p,x)
def identity(model):
    return {'run_id':RUN_ID,'model_key':model,'model_id':e.MODELS[model][0],'revision':e.MODELS[model][1], 'source_sha256':e.SOURCE,'kb_sha256':e.file_sha(KB),'prompt_sha256':e.protocol_hash(),'rubric_sha256':e.file_sha(ROOT/'rubric.md'),'payload_sha256':{r:e.payload_hash(r) for r in e.SOURCE},'runner_sha256':e.file_sha(__file__),'audit_sha256':e.file_sha(ROOT/'quality_audit.py'),'disclaimer_sha256':e.file_sha(ROOT/'disclaimer.txt'),'experiment_sha256':e.file_sha(ROOT/'experiment.py'),'decision_sha256':e.file_sha(DECISION),'input_limit':e.INPUT_LIMIT,'output_limit':e.OUTPUT_LIMIT,'seed':e.SEED,'mode':'pilot','versions':VERSIONS}
def inspect_answer(answer,ids,eos):
    return {'word_count':len(answer.split()),'target_words_ok':200<=len(answer.split())<=300,'over_300_words':len(answer.split())>300,'output_tokens':len(ids),'ended_eos':bool(ids and ids[-1] in eos),'hit_limit':len(ids)>=e.OUTPUT_LIMIT,'headings_ok':e.heading_check(answer)}
def accepted(r):return r.get('status')=='ok' and r.get('ended_eos') is True and r.get('hit_limit') is False and r.get('headings_ok') is True and r.get('mock') is False

def verify_row(out,model,r,kb):
    rid,condition=r['recording_id'],r['condition'];name=f'{rid}_{condition}'
    require((rid,condition) in ORDER and r['model_key']==model and r['model_id']==e.MODELS[model][0] and r['revision']==e.MODELS[model][1] and r['mock'] is False and r['run_mode']=='pilot','Неверная серия')
    prompt=e.prompt(rid,kb if condition=='with_mbz' else None);require((out/(name+'_prompt.txt')).read_bytes()==prompt.encode() and r['prompt_sha256']==e.sha(prompt.encode()),'Изменён промпт')
    require(r['kb_sha256']==(e.sha(kb.encode()) if condition=='with_mbz' else None),'Неверная МБЗ')
    require('answer' in r and isinstance(r['answer'],str),'Отсутствует исходный ответ')
    if 'answer' in r:
        require((out/(name+'_answer.txt')).read_bytes()==r['answer'].encode() and r['answer_sha256']==e.sha(r['answer'].encode()),'Изменён ответ')
        ids=read(out/(name+'_output_ids.json'));require(len(ids)==r['output_tokens'] and r['ended_eos']==bool(ids and ids[-1] in r['eos_token_ids']),'Изменены токены или EOS')
        require(e.heading_check(r['answer'])==r['headings_ok'],'Изменена проверка структуры')
        audit=qa.audit(r['answer'],rid);require(read(out/(name+'_audit.json'))==audit,'Изменён аудит')
        require(r['numeric_mismatches']==audit['labelled_numeric_mismatches'] and r['unclassified_numbers']==len(audit['unclassified_numbers']) and r['possible_blinding_leak']==bool(audit['possible_blinding_leak']),'Неверная сводка аудита')
        require(all(r.get(k)==v for k,v in inspect_answer(r['answer'],ids,r['eos_token_ids']).items()),'Неверные метрики ответа')
        require((out/(name+'_experimental_report.txt')).read_bytes()==(r['answer']+'\n\n'+qa.DISCLAIMER+'\n').encode(),'Изменён текст с дисклеймером')
        require(r['hit_limit']==(len(ids)>=e.OUTPUT_LIMIT) and r['status']==('ok' if r['ended_eos'] and not r['hit_limit'] and r['headings_ok'] and r['answer'].strip() else 'incomplete'),'Неверный статус')

def archive(out,model,export_dir):
    out=Path(out);export_dir=Path(export_dir);export_dir.mkdir(parents=True,exist_ok=True)
    files=sorted(p for p in out.rglob('*') if p.is_file());manifest={str(p.relative_to(out)):e.file_sha(p) for p in files}
    n=len(read(out/'results.json'));stamp=time.time_ns();dest=export_dir/f'{RUN_ID}_{model}_{n}cases_{stamp}.zip'
    with zipfile.ZipFile(dest,'x',zipfile.ZIP_DEFLATED) as z:
        for p in files:z.write(p,'series/pilot/'+model+'/'+str(p.relative_to(out)))
        z.writestr('checkpoint_manifest.json',json.dumps({'identity':identity(model),'files':manifest},ensure_ascii=False,indent=2))
    print('CHECKPOINT',dest.name,dest.stat().st_size,e.file_sha(dest),flush=True);return dest

def restore(zpath,out,model,expected_sha):
    out=Path(out);require(not out.exists(),'Восстановление только в пустой каталог');require(e.file_sha(zpath)==expected_sha,'SHA архива отличается от сохранённой квитанции')
    prefix='series/pilot/'+model+'/'
    with zipfile.ZipFile(zpath) as z:
        m=json.loads(z.read('checkpoint_manifest.json'));require(m['identity']==identity(model),'Иная серия или код');require(len(z.namelist())==len(set(z.namelist())) and set(z.namelist())=={'checkpoint_manifest.json'}|{prefix+n for n in m['files']},'Неполный архив')
        for n,h in m['files'].items():
            p=Path(n);require(not p.is_absolute() and '..' not in p.parts,'Недопустимый путь');require(e.sha(z.read(prefix+n))==h,'Хеш файла отличается')
        out.mkdir(parents=True)
        for n in m['files']:
            p=out/n;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(z.read(prefix+n))
    rows=read(out/'results.json');require(len(rows)==len({(r['recording_id'],r['condition']) for r in rows}),'Дубликаты')
    kb=KB.read_text(encoding='utf-8');[verify_row(out,model,r,kb) for r in rows]
    require(read(out/'identity.json')==identity(model),'Неверная identity')
    if rows:
        receipt=read(out/'cpu_preflight_receipt.json');require(receipt.get('run_id')==RUN_ID and receipt.get('preflight_passed')==8 and receipt.get(model+'_sha256')==e.file_sha(out/'preflight.json'),'Нет подтверждённого CPU preflight')
        checks=read(out/'preflight.json');meta=read(out/'environment.json');wanted={(rid,c):e.sha(p.encode()) for rid,c,p in e.pairs(kb)}
        require(all(meta.get(k)==v for k,v in identity(model).items()),'Неверная среда')
        require(len(checks)==4 and {(x['recording_id'],x['condition']):x['prompt_sha256'] for x in checks}==wanted,'Неполный preflight')
        lookup={(x['recording_id'],x['condition']):x for x in checks}
        require(all(0<x['input_tokens']<=e.INPUT_LIMIT and x['output_limit']==e.OUTPUT_LIMIT and x['input_tokens']+e.OUTPUT_LIMIT<=meta['architecture_context'] and x['truncation'] is False for x in checks),'Контекст не принят')
        require(all(all(r.get(k)==v for k,v in lookup[r['recording_id'],r['condition']].items()) for r in rows),'Ответ не соответствует preflight')
    return rows

class Session:
    def __init__(self,model,out,export_dir):
        self.key=model;self.out=Path(out);self.export_dir=Path(export_dir);self.model=None
        self.kb=KB.read_bytes().decode('utf-8');e.verify_pilot_release(read(DECISION),e.sha(self.kb.encode()));require(read(ROOT/'inputs/source_manifest.json')['local_test_only'] is False,'Mock запрещён');require(e.file_sha(KB)==e.KB_CANDIDATE_SHA,'Неверная компактная МБЗ')
        for rid in e.SOURCE:e.check_pair(e.prompt(rid),e.prompt(rid,self.kb),self.kb)
        if self.out.exists():
            require(read(self.out/'identity.json')==identity(model),'Несовместимый checkpoint');self.rows=read(self.out/'results.json');[verify_row(self.out,model,r,self.kb) for r in self.rows]
        else:
            self.out.mkdir(parents=True);self.rows=[];dump(self.out/'identity.json',identity(model));dump(self.out/'results.json',[])
        self.tasks={(rid,c):p for rid,c,p in e.pairs(self.kb)}
    def preflight(self):
        import torch, transformers, accelerate, bitsandbytes as bnb
        from transformers import AutoProcessor,AutoConfig
        from huggingface_hub import HfApi
        require(torch.cuda.is_available() and 'T4' in torch.cuda.get_device_name(0),'Требуется чистая T4')
        require(all(getattr(m,'__version__')==VERSIONS[k] for k,m in [('transformers',transformers),('accelerate',accelerate),('bitsandbytes',bnb)]),'Версии библиотек отличаются')
        self.token=None
        try:
            from google.colab import userdata
            self.token=userdata.get('HF_TOKEN')
        except Exception:pass
        mid,rev=e.MODELS[self.key];require(HfApi().model_info(mid,revision=rev,token=self.token).sha==rev,'Неверная ревизия')
        self.processor=AutoProcessor.from_pretrained(mid,revision=rev,token=self.token);cfg=AutoConfig.from_pretrained(mid,revision=rev,token=self.token);self.arch=int(cfg.get_text_config().max_position_embeddings)
        self.meta={**identity(self.key),'python':platform.python_version(),'torch':torch.__version__,'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name(0),'vram_total':torch.cuda.get_device_properties(0).total_memory,'architecture_context':self.arch,'chat_template_sha256':e.sha(str(self.processor.chat_template).encode()),'quantization':'NF4 double quant','compute_dtype':'float16','attention':'sdpa','do_sample':False,'thinking':False}
        self.checks={}
        for (rid,c),p in self.tasks.items():
            _,v=e.preflight(self.processor,p,self.arch);self.checks[rid,c]=v
        rows=[{'recording_id':rid,'condition':c,**v} for (rid,c),v in self.checks.items()]
        if (self.out/'preflight.json').exists():require(read(self.out/'preflight.json')==rows,'Изменена токенизация')
        if (self.out/'environment.json').exists():
            old=read(self.out/'environment.json');require(all(old.get(k)==v for k,v in self.meta.items()),'Среда отличается; не смешивать результаты');self.meta=old
        dump(self.out/'preflight.json',rows);dump(self.out/'environment.json',self.meta);print('PREFLIGHT 4/4',[(r['recording_id'],r['condition'],r['input_tokens']) for r in rows]);return self.checkpoint()
    def load(self):
        require(getattr(self,'cpu_verified',False),'Сначала подтвердить 8/8 CPU preflight')
        if self.model is not None:return
        if len(self.rows)==4:return
        import torch,numpy as np,bitsandbytes as bnb
        from transformers import AutoModelForMultimodalLM,BitsAndBytesConfig
        random.seed(e.SEED);np.random.seed(e.SEED);torch.manual_seed(e.SEED);torch.cuda.manual_seed_all(e.SEED)
        mid,rev=e.MODELS[self.key];q=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.float16)
        start=time.perf_counter();self.model=AutoModelForMultimodalLM.from_pretrained(mid,revision=rev,token=self.token,quantization_config=q,dtype=torch.float16,device_map={'':0},attn_implementation='sdpa').eval();torch.cuda.synchronize()
        linear4=sum(isinstance(m,bnb.nn.Linear4bit) for m in self.model.modules());require(linear4>0 and all(p.device.type=='cuda' for p in self.model.parameters()),'Размещение/квантизация не подтверждены')
        self.meta.update(load_s=time.perf_counter()-start,linear4=linear4,parameter_devices=sorted({str(p.device) for p in self.model.parameters()}),gpu_free_after_load_bytes=int(torch.cuda.mem_get_info()[0]));dump(self.out/'environment.json',self.meta)
    def case(self,rid,condition):
        import torch
        key=(rid,condition);require(key in ORDER,'Неизвестный случай')
        if any((r['recording_id'],r['condition'])==key for r in self.rows):print('Сохранённый исходный результат, не генерировать заново',key);return self.checkpoint()
        name=rid+'_'+condition
        require(not any((self.out/(name+suffix)).exists() for suffix in ('_answer.txt','_output_ids.json','_experimental_report.txt')),'Сырой результат без строки реестра: сохранить и разобрать, не перегенерировать')
        require(getattr(self,'cpu_verified',False),'Сначала подтвердить 8/8 CPU preflight');require(self.model is not None,'Модель не загружена');p=self.tasks[key];name=rid+'_'+condition;check=self.checks[key];enc,again=e.preflight(self.processor,p,self.arch);require(again==check,'Токенизация изменилась')
        (self.out/(name+'_prompt.txt')).write_bytes(p.encode());n=check['input_tokens'];enc=enc.to('cuda');gc.collect();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();t=time.perf_counter();free_before,total_before=torch.cuda.mem_get_info()
        try:
            with torch.inference_mode(): output=self.model.generate(**enc,max_new_tokens=e.OUTPUT_LIMIT,do_sample=False,use_cache=True,pad_token_id=self.processor.tokenizer.pad_token_id if self.processor.tokenizer.pad_token_id is not None else self.processor.tokenizer.eos_token_id)
            torch.cuda.synchronize();elapsed=time.perf_counter()-t;require(torch.equal(output[0,:n],enc.input_ids[0]),'Изменён префикс')
            ids=output[0,n:].tolist();answer=self.processor.tokenizer.decode(ids,skip_special_tokens=True);eos=self.model.generation_config.eos_token_id;eos=eos if isinstance(eos,list) else [eos];v=inspect_answer(answer,ids,eos);v['eos_token_ids']=eos
            r=dict(recording_id=rid,condition=condition,model_key=self.key,model_id=e.MODELS[self.key][0],revision=e.MODELS[self.key][1],run_mode='pilot',mock=False,**check,kb_sha256=e.file_sha(KB) if condition=='with_mbz' else None,answer=answer,answer_sha256=e.sha(answer.encode()),seconds=elapsed,vram_peak=torch.cuda.max_memory_allocated(),vram_reserved_peak=torch.cuda.max_memory_reserved(),gpu_free_before_bytes=int(free_before),gpu_total_bytes=int(total_before),**v)
            r['status']='ok' if v['ended_eos'] and not v['hit_limit'] and v['headings_ok'] and answer.strip() else 'incomplete'
            (self.out/(name+'_answer.txt')).write_bytes(answer.encode());dump(self.out/(name+'_output_ids.json'),ids);audit=qa.audit(answer,rid);dump(self.out/(name+'_audit.json'),audit);r['numeric_mismatches']=audit['labelled_numeric_mismatches'];r['unclassified_numbers']=len(audit['unclassified_numbers']);r['possible_blinding_leak']=bool(audit['possible_blinding_leak']);(self.out/(name+'_experimental_report.txt')).write_bytes((answer+'\n\n'+qa.DISCLAIMER+'\n').encode());self.rows.append(r);dump(self.out/'results.json',self.rows);verify_row(self.out,self.key,r,self.kb);print(name,r['status'],v,flush=True)
        except Exception:
            import traceback
            stamp=time.time_ns();(self.out/f'{name}_error_{stamp}.txt').write_text(traceback.format_exc(),encoding='utf-8');dump(self.out/f'{name}_error_{stamp}_memory.json',{'input_tokens':n,'output_limit':e.OUTPUT_LIMIT,'gpu_free_before_bytes':int(free_before),'gpu_total_bytes':int(total_before),'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'peak_reserved_bytes':torch.cuda.max_memory_reserved()});self.checkpoint();raise
        finally:gc.collect();torch.cuda.empty_cache()
        return self.checkpoint()
    def checkpoint(self):return archive(self.out,self.key,self.export_dir)
    def finish(self):
        require(len(self.rows)==4,'Не все четыре текста получены')
        import csv
        fields=['recording_id','condition','status','input_tokens','output_tokens','word_count','ended_eos','hit_limit','headings_ok','over_300_words','numeric_mismatches','unclassified_numbers','possible_blinding_leak','seconds','vram_peak','vram_reserved_peak','answer_sha256']
        with (self.out/'technical_summary.csv').open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(self.rows)
        dump(self.out/'status.json',{'real_outputs':len(self.rows),'accepted':sum(accepted(r) for r in self.rows),'medical_expertise':False,'main_release':False,'run_id':RUN_ID});return self.checkpoint()


def cpu_preflight(out):
    """Read-only token audit, no weights or medical/pilot admission required."""
    import csv,traceback
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    kb=KB.read_bytes().decode('utf-8');require(e.sha(kb.encode())==e.KB_CANDIDATE_SHA,'Неверная МБЗ')
    require(read(ROOT/'inputs/source_manifest.json')['local_test_only'] is False,'Нужен фактический комплект')
    tasks=e.pairs(kb); rows_all=[]; errors={}; meta_all={}
    for rid in e.SOURCE:e.check_pair(e.prompt(rid),e.prompt(rid,kb),kb)
    for rid,cond,text in tasks:(out/f'{rid}_{cond}_prompt.txt').write_bytes(text.encode())
    def save_progress():
        fields=['model','recording','condition','input_tokens','raw_text_tokens','chat_template_increment','standalone_prompt_tokens','standalone_data_tokens','standalone_kb_tokens','input_limit','output_reserve','input_plus_reserve','architecture_context','context_ok','prompt_sha256','rendered_sha256']
        with (out/'token_budget_detail.csv').open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rows_all)
        with (out/'token_budget.csv').open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=['model','recording','without_mbz','with_mbz','kb_increment','input_limit','output_reserve']);w.writeheader()
            for model in e.MODELS:
                for rid in e.SOURCE:
                    lookup={x['condition']:x['input_tokens'] for x in rows_all if x['model']==model and x['recording']==rid}
                    if lookup:
                        a,b=lookup.get('without_mbz'),lookup.get('with_mbz');w.writerow(dict(model=model,recording=rid,without_mbz=a,with_mbz=b,kb_increment=b-a if a is not None and b is not None else None,input_limit=e.INPUT_LIMIT,output_reserve=e.OUTPUT_LIMIT))
        dump(out/'status.json',{'run_id':RUN_ID,'preflight_passed':sum(x['context_ok'] for x in rows_all),'measured_cases':len(rows_all),'actual_generations':0,'input_limit':e.INPUT_LIMIT,'output_limit':e.OUTPUT_LIMIT,'errors':errors})
    save_progress()
    try:
        from transformers import AutoProcessor,AutoConfig
        from huggingface_hub import HfApi
        import transformers
        require(transformers.__version__==VERSIONS['transformers'],'Версия transformers отличается')
    except Exception:
        errors['dependencies']=traceback.format_exc();save_progress();raise
    token=None
    try:
        from google.colab import userdata
        token=userdata.get('HF_TOKEN')
    except Exception:pass
    for key,(mid,rev) in e.MODELS.items():
        try:
            require(HfApi().model_info(mid,revision=rev,token=token).sha==rev,'Неверная ревизия')
            processor=AutoProcessor.from_pretrained(mid,revision=rev,token=token)
            cfg=AutoConfig.from_pretrained(mid,revision=rev,token=token)
            arch=int(cfg.get_text_config().max_position_embeddings)
            count=lambda s:len(processor.tokenizer.encode(s,add_special_tokens=False))
            pt=count((ROOT/'prompt_ru.txt').read_text(encoding='utf-8').strip());kt=count(kb)
            meta={'standalone_prompt_tokens':pt,'standalone_kb_tokens':kt,'mode':'preflight','run_id':RUN_ID,'model_id':mid,'revision':rev,'architecture_context':arch,'kb_sha256':e.sha(kb.encode()),'prompt_sha256':e.protocol_hash(),'payload_sha256':{k:e.payload_hash(k) for k in e.SOURCE},'chat_template_sha256':e.sha(str(processor.chat_template).encode()),'transformers':transformers.__version__}
            dump(out/key/'environment.json',meta);rows=[]
            for rid,cond,p in tasks:
                _,v=e.preflight(processor,p,arch,enforce=False)
                rows.append({'recording_id':rid,'condition':cond,**v});dump(out/key/'preflight.json',rows)
                n=v['input_tokens'];raw=count(p);data=p.split('<ДАННЫЕ>\n',1)[1].split('\n</ДАННЫЕ>',1)[0]
                rows_all.append(dict(model=key,recording=rid,condition=cond,**v,raw_text_tokens=raw,chat_template_increment=n-raw,standalone_prompt_tokens=pt,standalone_data_tokens=count(data),standalone_kb_tokens=kt if cond=='with_mbz' else 0,input_limit=e.INPUT_LIMIT,output_reserve=e.OUTPUT_LIMIT,input_plus_reserve=n+e.OUTPUT_LIMIT,architecture_context=arch,context_ok=0<n<=e.INPUT_LIMIT and n+e.OUTPUT_LIMIT<=arch));save_progress()
            print(key,[(x['recording_id'],x['condition'],x['input_tokens']) for x in rows],flush=True)
        except Exception:
            errors[key]=traceback.format_exc();save_progress()
    save_progress();require(not errors and len(rows_all)==8,'Не все восемь запросов измерены; см. status.json')
    e.verify_preflight_reports(out,kb)
    return out

def verify_cpu_against_gpu(session,cpu_root):
    e.verify_preflight_reports(cpu_root,session.kb)
    meta=read(Path(cpu_root)/session.key/'environment.json')
    require(meta['architecture_context']==session.arch and meta['chat_template_sha256']==session.meta['chat_template_sha256'],'CPU/GPU шаблон отличается')
    require(read(Path(cpu_root)/session.key/'preflight.json')==read(session.out/'preflight.json'),'CPU/GPU токенизация отличается')
    session.cpu_verified=True
    dump(session.out/'cpu_preflight_receipt.json',{'run_id':RUN_ID,'preflight_passed':8,'qwen_sha256':e.file_sha(Path(cpu_root)/'qwen/preflight.json'),'gemma_sha256':e.file_sha(Path(cpu_root)/'gemma/preflight.json')})
