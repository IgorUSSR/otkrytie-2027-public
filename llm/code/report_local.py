"""CPU 08/09. Restore only real v0.6.10 checkpoints; no invented expert scores."""
from pathlib import Path
import argparse, csv, json
import run_one as r
import downstream as d
import quality_audit as qa
from analysis_v06 import technical_comparison
from report_documents import make_graphs,make_documents

def report(qwen,qs,gemma,gs,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=False);series=out/'series'/'pilot';rows=[]
    for model,z,sha in [('qwen',qwen,qs),('gemma',gemma,gs)]:
        rows+=r.restore(Path(z),series/model,model,sha)
    summary=[]
    for x in rows:
        a=qa.audit(x['answer'],x['recording_id'])
        fields=['model_key','recording_id','condition','status','input_tokens','output_tokens','word_count','ended_eos','hit_limit','headings_ok','target_words_ok','over_300_words','seconds','vram_peak','vram_reserved_peak','answer_sha256']
        row={k:x[k] for k in fields}
        row.update({k:a[k] for k in ('labelled_value_mismatches','labelled_unit_flags','named_count_flags','feature_mentions_count','direction_mentions_count','internal_citation_groups')});row.update(unclassified_numbers=len(a['unclassified_numbers']),possible_blinding_leak=bool(a['possible_blinding_leak']),remaining_blinding_leak=bool(a['remaining_blinding_leak']),format_flag_count=len(a['format_flags']),style_review_count=len(a['style_review']),method_range_review_count=len(a['method_range_review']));summary.append(row)
    if summary:
        with (out/'technical_summary.csv').open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
    accepted=sum(r.accepted(x) for x in rows);status={'run_id':r.RUN_ID,'raw_outputs':len(rows),'accepted':accepted,'expert_documents':False,'scientific_scores':'awaiting','main_release':False,'medical_expertise':False,'possible_blinding_leaks':sum(bool(x['possible_blinding_leak']) for x in summary),'remaining_leaks':sum(bool(x['remaining_blinding_leak']) for x in summary),'scope':'technical checks; scientific/medical review open'};r.dump(out/'status.json',status)
    if len(rows)==8 and accepted==8:
        d.load_series(series,r.KB,r.DECISION,series_mode='pilot')
        graphs=out/'graphs';make_graphs(graphs);make_documents(rows,out/'expert_pilot',graphs);d.pilot_summary(series,out/'pilot_technical',r.KB,r.DECISION)
        technical_comparison(r.ROOT/'inputs/v05_technical_summary.csv',out/'technical_summary.csv',out/'technical_v05_v0610')
        status['expert_documents']=True;status['expert_release']=not any(x['remaining_blinding_leak'] for x in summary);r.dump(out/'status.json',status)
    return out
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('qwen');p.add_argument('qwen_sha');p.add_argument('gemma');p.add_argument('gemma_sha');p.add_argument('out');a=p.parse_args();report(a.qwen,a.qwen_sha,a.gemma,a.gemma_sha,a.out)
