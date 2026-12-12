"""One persistent run directory; immutable ZIPs and verified receipts. No generation in local self-tests."""
from pathlib import Path
import argparse, json, shutil, tempfile, time, traceback
import experiment as e
import run_one as r
from archive_io import pack_dir, unpack_verified


def persist(src, dest, kind, receipt=None):
    src, dest = Path(src), Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / src.name
    h = e.file_sha(src)
    if path.exists():
        r.require(e.file_sha(path) == h, 'Архив с таким именем уже существует с другими байтами')
    else:
        tmp = dest / (src.name + '.partial')
        r.require(not tmp.exists(), 'Незавершённое копирование: проверьте .partial')
        shutil.copyfile(src, tmp)
        r.require(e.file_sha(tmp) == h, 'Ошибка сохранения Drive')
        tmp.rename(path)
    r.require(e.file_sha(path) == h, 'Не удалось прочитать сохранённый ZIP')
    data = {'run_id': r.RUN_ID, 'kind': kind, 'file': path.name, 'sha256': h, 'bytes': path.stat().st_size}
    if receipt: e.dump(dest / receipt, data)
    print('SAVED', path, h, flush=True)
    return data


def get_receipt(dest, name, kind):
    dest = Path(dest); data = e.read(dest/name)
    r.require(data.get('run_id') == r.RUN_ID and data.get('kind') == kind, 'Квитанция другой серии/этапа')
    r.require(Path(data['file']).name == data['file'], 'Неверное имя архива')
    p = dest/data['file']
    r.require(p.is_file() and p.stat().st_size == data['bytes'] and e.file_sha(p) == data['sha256'], 'Архив не совпадает с квитанцией')
    return p, data['sha256']


def stage05(dest, work):
    dest, work = Path(dest), Path(work)
    receipt='preflight_receipt.json'
    if (dest/receipt).exists():
        p,h=get_receipt(dest,receipt,'preflight');cpu=unpack_verified(p,work/'verified_preflight',h);e.verify_preflight_reports(cpu,r.KB.read_text(encoding='utf-8'));r.require(e.read(cpu/'status.json')['preflight_passed']==8,'Неполный preflight');return
    out=work/'preflight'
    try:
        r.cpu_preflight(out)
        persist(pack_dir(out,work/f'{r.RUN_ID}_preflight_{time.time_ns()}.zip'),dest,'preflight',receipt)
    except Exception:
        out.mkdir(exist_ok=True)
        (out/'preflight_error.txt').write_text(traceback.format_exc(),encoding='utf-8')
        persist(pack_dir(out,work/f'{r.RUN_ID}_preflight_FAILED_{time.time_ns()}.zip'),dest,'preflight_failed')
        raise


def stage_model(model,dest,work):
    dest,work=Path(dest),Path(work)
    final=f'{model}_final_receipt.json'; resume=f'{model}_resume_receipt.json'
    if (dest/final).exists():
        p,h=get_receipt(dest,final,model+'_final');rows=r.restore(p,work/'verified_final',model,h);r.require(len(rows)==4 and all(r.accepted(x) for x in rows),'Итог не принят');return
    p,h=get_receipt(dest,'preflight_receipt.json','preflight');cpu=unpack_verified(p,work/'verified_preflight',h)
    e.verify_preflight_reports(cpu,r.KB.read_text(encoding='utf-8'));r.require(e.read(cpu/'status.json')['preflight_passed']==8,'Неполный preflight')
    # Sequential only: Gemma follows the confirmed Qwen final archive.
    if model=='gemma':
        q,qh=get_receipt(dest,'qwen_final_receipt.json','qwen_final');rows=r.restore(q,work/'verified_qwen', 'qwen',qh);r.require(len(rows)==4 and all(r.accepted(x) for x in rows),'Qwen не принят')
    out=work/'model';exports=work/'checkpoints'
    existing=sorted(dest.glob(f'{r.RUN_ID}_{model}_*cases_*.zip'),key=lambda p:int(p.stem.rsplit('_',1)[1]))
    if existing:
        r.require((dest/resume).exists(),'Сохранён архив без квитанции. Проверить и восстановить, не повторять генерацию')
    if (dest/resume).exists():
        p,h=get_receipt(dest,resume,model+'_checkpoint');r.require(not existing or existing[-1]==p,'Найдена более новая контрольная точка без квитанции. Не повторять генерацию');r.restore(p,out,model,h)
    s=r.Session(model,out,exports)
    r.require(all(r.accepted(x) for x in s.rows),'В checkpoint есть незавершённый ответ. Не продолжать до проверки целостности результатов')
    try:
        if len(s.rows)<4:
            s.preflight();r.verify_cpu_against_gpu(s,cpu);persist(s.checkpoint(),dest,model+'_checkpoint',resume)
            s.load();persist(s.checkpoint(),dest,model+'_checkpoint',resume)
            for rid,c in r.ORDER:
                if any((x['recording_id'],x['condition'])==(rid,c) for x in s.rows):continue
                persist(s.case(rid,c),dest,model+'_checkpoint',resume)
                r.require(r.accepted(s.rows[-1]),'Незавершённый ответ сохранён; остановка без повтора')
        else:
            # All four restored and verified; no tokenizer or weight reload.
            r.require(e.read(out/'preflight.json')==e.read(cpu/model/'preflight.json'),'Восстановленный preflight отличается от CPU')
        z=s.finish();persist(z,dest,model+'_checkpoint',resume)
        r.require(len(s.rows)==4 and all(r.accepted(x) for x in s.rows),'Есть незавершённое заключение; не перегенерировать автоматически')
        persist(z,dest,model+'_final',final)
    except Exception:
        (out/f'pipeline_error_{time.time_ns()}.txt').write_text(traceback.format_exc(),encoding='utf-8')
        persist(s.checkpoint(),dest,model+'_checkpoint',resume)
        raise
    finally:
        if s.model is not None:
            del s.model
            import gc,torch
            gc.collect();torch.cuda.empty_cache()


def stage08(dest,work):
    import report_local
    dest,work=Path(dest),Path(work)
    q,qs=get_receipt(dest,'qwen_final_receipt.json','qwen_final');g,gs=get_receipt(dest,'gemma_final_receipt.json','gemma_final');out=work/'report'
    build='report_build_receipt.json'
    if (dest/build).exists():
        private,ph=get_receipt(dest,build,'report_private');unpack_verified(private,out,ph)
        if (dest/'report_receipt.json').exists():
            final,fh=get_receipt(dest,'report_receipt.json','report_private');r.require(final==private and fh==ph,'Итоговый PRIVATE отличается от build')
    else:
        r.require(not list(dest.glob(f'{r.RUN_ID}_PRIVATE*.zip')),'Найден PRIVATE без квитанции; не создавать другой ключ ослепления')
        report_local.report(q,qs,g,gs,out)
        private=pack_dir(out,work/f'{r.RUN_ID}_PRIVATE_{time.time_ns()}.zip')
        persist(private,dest,'report_private',build)
    status=e.read(out/'status.json')
    r.require(status.get('raw_outputs')==8 and status.get('accepted')==8 and status.get('expert_documents') is True,'08 не принят; PRIVATE сохранён для диагностики')
    if status['expert_documents']:
        for step,dirname in [('STEP1','STEP1_INPUT_ONLY'),('STEP2','STEP2_EXPERT_ONLY')]:
            receipt=step+'_receipt.json'
            if (dest/receipt).exists():
                z,h=get_receipt(dest,receipt,step);verified=unpack_verified(z,work/('verified_'+step),h)
                expected={str(f.relative_to(out/'expert_pilot'/dirname)):e.file_sha(f) for f in (out/'expert_pilot'/dirname).rglob('*') if f.is_file()}
                actual={str(f.relative_to(verified)):e.file_sha(f) for f in verified.rglob('*') if f.is_file()}
                r.require(actual==expected,'Комплект эксперта не соответствует PRIVATE')
            else:
                r.require(not list(dest.glob(f'{r.RUN_ID}_{step}_*.zip')),'Экспертный ZIP без квитанции; ручная проверка')
                persist(pack_dir(out/'expert_pilot'/dirname,work/f'{r.RUN_ID}_{step}_{time.time_ns()}.zip'),dest,step,receipt)
    e.dump(dest/'report_receipt.json',e.read(dest/build))
    print('STATUS',status,'STEP2 передавать только после проверки остаточных флагов',flush=True)


def stage09(dest,work):
    import downstream as d
    import analysis_v06 as a
    dest,work=Path(dest),Path(work)
    # Coordinator provides this actual receipt only after independent evaluations are frozen.
    if (dest/'analysis_receipt.json').exists():
        p,h=get_receipt(dest,'analysis_receipt.json','analysis_private');unpack_verified(p,work/'verified_analysis',h);return
    p,h=get_receipt(dest,'report_receipt.json','report_private');report=unpack_verified(p,work/'verified_report',h)
    p,h=get_receipt(dest,'evaluation_receipt.json','independent_evaluation');E=unpack_verified(p,work/'evaluations',h)
    core=E/'expert_scores.csv';groups=E/'group_scores.csv';mapping=E/'mapping.json';manifest=E/'evaluation_manifest.json';style=E/'style_scores.csv'
    r.require(e.read(manifest).get('origin')=='human_preliminary','Нужны фактические независимые оценки врача, не ИИ-аудит')
    r.require(e.file_sha(mapping)==e.file_sha(report/'expert_pilot/PRIVATE_DO_NOT_SHARE/mapping.json'),'Ключ не соответствует серии 08')
    out=work/'analysis';out.mkdir()
    d.analyze(core,mapping,out/'core',group_scores_path=groups,series_mode='pilot',evaluation_manifest_path=manifest)
    a.style_analysis(style,mapping,core,manifest,out/'style')
    persist(pack_dir(out,work/f'{r.RUN_ID}_analysis_PRIVATE.zip'),dest,'analysis_private','analysis_receipt.json')


def main(stage,dest,work=None):
    dest=Path(dest);dest.mkdir(parents=True,exist_ok=True)
    work=Path(work or tempfile.mkdtemp(prefix=r.RUN_ID+'_'));work.mkdir(parents=True,exist_ok=True)
    r.require(not list(dest.glob('*.partial')),'Найдены .partial: сначала ручная сверка')
    if stage!='05':
        r.DECISION=dest/'pilot_release_decision.json'
        r.require(r.DECISION.is_file(),'Требуется документированный допуск в каталоге серии; 05 разрешён отдельно')
        e.verify_pilot_release(e.read(r.DECISION),e.file_sha(r.KB))
    # All stages must run sequentially. Receipts identify the last verified state, never infer success from name.
    if stage=='05':stage05(dest,work)
    elif stage in ('06','07'):stage_model({'06':'qwen','07':'gemma'}[stage],dest,work)
    elif stage=='08':stage08(dest,work)
    elif stage=='09':stage09(dest,work)
    else:raise ValueError('Неизвестный этап')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['05','06','07','08','09']);p.add_argument('dest');p.add_argument('--work');args=p.parse_args();main(args.stage,args.dest,args.work)
