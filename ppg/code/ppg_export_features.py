"""Final candidate export. No modelled intervals or values enter observed feature JSON."""
from pathlib import Path
import argparse, hashlib, json
import numpy as np
import pandas as pd
from ppg_consensus_reconstruction import stats, FIELDS, runs

UNITS=dict(pulse_bpm='bpm',ppi_mean_ms='ms',rmssd_ms='ms',sd_ppi_ms='ms',rise_ms='ms',fall_ms='ms',fwhm_ms='ms',slope_code_per_s='normalized optical code/s',area_code_s='normalized optical code*s',raw_range_code='normalized optical code',ac_code='normalized optical code',dc_code='normalized optical code',ac_dc_pct='%')

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def run(src,out):
    out.mkdir(parents=True,exist_ok=False)
    rows=[]; blocks=[]; checks=[]
    for rid in ('A02','B04'):
        q=pd.read_csv(src/f'{rid}_observed_ppi.csv'); m=pd.read_csv(src/f'{rid}_paired_cycles.csv'); r=json.loads((src/f'{rid}_features_v0.6.json').read_text());model=pd.read_csv(src/f'{rid}_modelled_ppi.csv')
        assert set(q.origin)=={'observed_consensus'} and set(model.origin)<={'modelled_not_measured'}
        assert (q.end_s>q.start_s).all() and (q.start_s.to_numpy()[1:]>=q.end_s.to_numpy()[:-1]-1e-8).all()
        assert np.allclose(q.consensus,1000*(q.end_s-q.start_s),atol=1e-8)
        assert np.allclose(q.consensus,(q.adaptive+q.color)/2,atol=1e-8)
        for k in ('adaptive','color','consensus'):
            a=stats(q,k)
            for f,v in a.items():assert np.isclose(v,r['observed_method_comparison'][k][f],rtol=1e-8,atol=1e-8)
        assert set(r['features'])==set(UNITS)
        assert len(m)==r['paired_cycles']
        for f in FIELDS:
            assert np.allclose(m[f+'_consensus'],(m[f+'_adaptive']+m[f+'_color'])/2)
            assert np.isclose(m[f+'_consensus'].median(),r['features'][f]['candidate'])
        for f in ('pulse_bpm','ppi_mean_ms','rmssd_ms','sd_ppi_ms'):
            assert np.isclose(stats(q,'consensus')[f],r['features'][f]['candidate'])
        # Never pass a combined model/observation table into the primary calculation.
        for j,g in enumerate(runs(q)):
            blocks.append(dict(recording_id=rid,run=j,block=int(g.block.iloc[0]),start_s=float(g.start_s.iloc[0]),end_s=float(g.end_s.iloc[-1]),**stats(g,'consensus')))
        for f,v in r['features'].items():
            v.update(unit=UNITS[f],source='observed_consensus_intervals' if f not in FIELDS else 'paired_observed_cycle_feature_medians',physiological_validation='not_performed',range_kind='method_sensitivity_not_confidence_interval')
            rows.append(dict(recording_id=rid,feature=f,value=v['candidate'],unit=v['unit'],method_min=v['method_range'][0],method_max=v['method_range'][1],status=v['status']))
        # Separate physical observations from modelling, even in filenames and JSON schema.
        model_report={k:r[k] for k in ('recording_id','model','unobserved_edges_s')};model_report['use']='visualization_and_sensitivity_only';(out/f'{rid}_model_only.json').write_text(json.dumps(model_report,ensure_ascii=False,indent=2,allow_nan=False))
        r.pop('model');r['minute_prv_available']=False;r['observed_coverage_pct']=r['observed']['support_s']/60*100;r['modelled_values_in_features']=False;r['manual_peak_annotation_required']=False;r['approval_status']='candidate_pending_colab_and_protocol_acceptance';r['source_sha256']={name:sha(src/name) for name in (f'{rid}_observed_ppi.csv',f'{rid}_paired_cycles.csv',f'{rid}_template.csv',f'{rid}_unwarped_template.csv')}
        r['limitations'].append('All 13 values are conditional/ descriptive candidate values, not clinical measurements. No full-minute PRV. Morphology is median of paired observed cycle estimates; template FWHM separate. Data are PPG, not ECG.')
        assert r['approved_for_main_experiment'] is False
        (out/f'{rid}_observed_features_v0.6.json').write_text(json.dumps(r,ensure_ascii=False,indent=2,allow_nan=False));checks.append(dict(recording_id=rid,features=13,intervals=len(q),cycles=len(m),checks='passed',modelled_rows_excluded=len(model)))
    pd.DataFrame(rows).to_csv(out/'feature_comparison.csv',index=False);pd.DataFrame(blocks).to_csv(out/'contiguous_observed_runs.csv',index=False);(out/'verification.json').write_text(json.dumps(checks,indent=2));print(checks)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('out',type=Path);a=p.parse_args();run(a.source,a.out)
