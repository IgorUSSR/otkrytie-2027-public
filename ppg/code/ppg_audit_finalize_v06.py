"""Independent numerical/provenance checks and research candidate export. No LLM inference."""
from pathlib import Path
import argparse,hashlib,json,zipfile
import numpy as np,pandas as pd
from scipy.integrate import trapezoid
from scipy.signal import savgol_filter
from ppg_consensus_reconstruction import FIELDS,stats
from ppg_export_features import UNITS
from ppg_sdr_math_candidate import load_signal
from ppg_verify_video import sha

TIMING=['pulse_bpm','ppi_mean_ms','rmssd_ms','sd_ppi_ms'];KEYS=['block','cycle0','cycle1'];ATOL=1e-8;RTOL=1e-8

def same(x,y):
    if x is None or y is None:return x is None and y is None
    return bool(np.isclose(x,y,rtol=RTOL,atol=ATOL))
def close(x,y):assert same(x,y),(x,y)

def check_baseline(root,reference,out):
    if reference is None or not reference.is_file():
        (out/'baseline_comparison_status.json').write_text(json.dumps({'status':'reference_missing','required_for_colab_acceptance':True}));return 0
    assert sha(reference)=='c3e8ff83d47e92c37c2141999a9b97928dc3c4be4f5a156c9b60aee3c7add86f'
    rows=[]
    with zipfile.ZipFile(reference) as z:
        for name in sorted(z.namelist()):
            if not name.endswith('.csv') or not name.startswith(('AB_SDR_pilot/','AB_SDR_native/','AB_adaptive_results/','ppg_spatial_run/results/')):continue
            p=root/name;assert p.is_file(),name
            a=pd.read_csv(p);b=pd.read_csv(z.open(name));pd.testing.assert_frame_equal(a,b,check_exact=False,rtol=1e-7,atol=1e-9,check_dtype=False)
            cols=[k for k in a if pd.api.types.is_numeric_dtype(a[k]) and not pd.api.types.is_bool_dtype(a[k])];d=np.abs(a[cols].to_numpy(dtype=float)-b[cols].to_numpy(dtype=float));mx=float(np.nanmax(d)) if d.size and np.isfinite(d).any() else 0.
            rows.append(dict(file=name,rows=len(a),max_abs_difference=mx,status='passed'))
    pd.DataFrame(rows).to_csv(out/'baseline_comparison.csv',index=False);(out/'baseline_comparison_status.json').write_text(json.dumps({'status':'passed','csv_count':len(rows),'reference_sha256':sha(reference)}));return len(rows)

def independent_timing(q):
    assert len(q)>1 and set(q.origin)=={'observed_consensus'} and q[['start_s','end_s','adaptive','color','consensus']].apply(lambda x:np.isfinite(x).all()).all()
    v=1000*(q.end_s.to_numpy()-q.start_s.to_numpy());assert np.all(v>0) and np.allclose(v,q.consensus,rtol=RTOL,atol=ATOL)
    assert np.all(q.start_s.to_numpy()[1:]>=q.end_s.to_numpy()[:-1]-1e-8)
    adj=(q.block.to_numpy()[1:]==q.block.to_numpy()[:-1])&(np.diff(q.i0)==1)&(np.diff(q.i1)==1)&np.isclose(q.start_s.to_numpy()[1:],q.end_s.to_numpy()[:-1],rtol=0,atol=1e-8)
    d=np.diff(v)[adj];assert len(d)>0
    return dict(n=len(v),adjacent=len(d),support_s=float(v.sum()/1000),pulse_bpm=float(60000/v.mean()),ppi_mean_ms=float(v.mean()),rmssd_ms=float(np.sqrt(np.mean(d*d))),sd_ppi_ms=float(np.std(v,ddof=1)))

def verify_cycle(row,samples,raw_samples,raw_t,raw_v,smooth_t,smooth):
    assert set(samples.origin)=={'observed_optical_cycle'} and set(raw_samples.origin)=={'observed_optical_cycle'}
    t=samples.time_s.to_numpy();y=samples.baseline_removed_code.to_numpy();x=raw_samples.time_s.to_numpy();raw=raw_samples.raw_code.to_numpy();assert np.all(np.diff(t)>0) and np.all(np.diff(x)>0)
    assert raw_t[0]<=x[0]<x[-1]<=raw_t[-1] and smooth_t[0]<=t[0]<t[-1]<=smooth_t[-1]
    assert np.allclose(raw,np.interp(x,raw_t,raw_v),rtol=RTOL,atol=ATOL)
    s=np.interp(t,smooth_t,smooth);assert np.allclose(y,s-np.interp(t,[t[0],t[-1]],[s[0],s[-1]]),rtol=RTOL,atol=ATOL)
    close(t[0],row.left_s);close(t[-1],row.right_s);close(x[0],t[0]);close(x[-1],t[-1]);j=int(np.argmax(y));close(t[j],row.peak_s)
    ac=y[j];half=ac/2;left=np.flatnonzero(y[:j]<half)[-1];right=np.flatnonzero(y[j+1:]<half)[0]+j+1
    # Independent interpolation via weighted position between the two known samples.
    def crossing(k):return (t[k]*(y[k+1]-half)+t[k+1]*(half-y[k]))/(y[k+1]-y[k])
    dc=trapezoid(raw,x)/(x[-1]-x[0]);d=dict(rise_ms=(t[j]-t[0])*1000,fall_ms=(t[-1]-t[j])*1000,fwhm_ms=(crossing(right-1)-crossing(left))*1000,slope_code_per_s=np.max(np.diff(y[:j+1])/np.diff(t[:j+1])),area_code_s=trapezoid(np.maximum(y,0),t),raw_range_code=np.max(raw)-np.min(raw),ac_code=ac,dc_code=dc,ac_dc_pct=100*ac/dc)
    for k in FIELDS:close(d[k],getattr(row,k))
    assert int(np.count_nonzero((y[1:]>=half)!=(y[:-1]>=half)))==int(row.half_height_crossings)
    return d

def run(root,reference=None):
    out=root/'final_v06';out.mkdir(exist_ok=False);base=root/'consensus_v06';geo=root/'geometry_v06';bench=root/'method_audit_v06';assert (root/'video_audit.json').is_file()
    baseline_n=check_baseline(root,reference,out);selection=json.loads((bench/'selection.json').read_text());assert selection['timing']=='consensus' and selection['template']=='trimmed_mean_20pct'
    report=json.loads((geo/'geometry_summary.json').read_text());a=pd.read_csv(root/'AB_adaptive_results/intervals.csv');b=pd.read_csv(root/'ppg_spatial_run/results/intervals.csv');rows=[];checks=[]
    for case,rid,peer in [('A','A02','B'),('B','B04','Cb')]:
        q=pd.read_csv(base/f'{rid}_observed_ppi.csv');q0=a.query('case==@case and peer==@peer and roi==512 and method=="adaptive" and valid');q1=b.query('case==@case and peer==@peer and method=="baseline_color_quality" and valid');v=independent_timing(q)
        # Every accepted PPI must trace to one valid interval from each method, on the same block.
        for row in q.itertuples():
            p=q0[(q0.block==row.block)&(q0.interval_id==row.i0)];r=q1[(q1.block==row.block)&(q1.interval_id==row.i1)];assert len(p)==len(r)==1;p=p.iloc[0];r=r.iloc[0]
            assert abs(p.start_s-r.start_s)<=.12+ATOL and abs(p.end_s-r.end_s)<=.12+ATOL
            close(row.start_s,(p.start_s+r.start_s)/2);close(row.end_s,(p.end_s+r.end_s)/2);close(row.adaptive,p.ppi_ms);close(row.color,r.ppi_ms)
            assert .25+10*row.block<=row.start_s<row.end_s<=.25+10*(row.block+1)
        assert len(q)==(53 if case=='A' else 36);assert v['adjacent']==(47 if case=='A' else 33)
        old=json.loads((root/'final_v05'/f'{rid}_observed_features_v0.6.json').read_text());
        for k,z in v.items():close(z,old['observed'][k])
        # Independent check of all 9 per-cycle geometry descriptors using recorded sample arrays.
        d=pd.read_csv(geo/f'{rid}_geometry_cycles.csv');d=d[d.accepted].copy();s=pd.read_csv(geo/f'{rid}_geometry_samples.csv');rs=pd.read_csv(geo/f'{rid}_raw_cycle_samples.csv');assert len(d)==report[rid]['accepted_geometry_cycles'] and len(d)>0 and not d.duplicated(KEYS).any()
        original=pd.read_csv(root/'AB_SDR_pilot'/f'{case}_rgb_60s.csv');raw_t=original.time_s.to_numpy();raw_v=original.R_mean.to_numpy();t=.25+np.arange(3600)/60;t=t[(t>=raw_t[0])&(t<=raw_t[-1])];window=int(report[rid]['window']);smooth=-savgol_filter(np.interp(t,raw_t,raw_v),window,2)
        _,_,rm=load_signal(root/'AB_SDR_pilot'/f'{case}_rgb_60s.csv','R');_,_,pm=load_signal(root/('AB_SDR_native' if peer=='Cb' else 'AB_SDR_pilot')/f'{case}_rgb_60s.csv','G' if peer=='Cb' else peer)
        assert len(t)==len(rm)==len(pm);paired=pd.read_csv(base/f'{rid}_paired_cycles.csv');ids=set(map(tuple,paired[KEYS].to_numpy()));verified=[]
        for row in d.itertuples():
            key=tuple(getattr(row,k) for k in KEYS);assert key in ids;assert .25+10*row.block<=row.left_s<row.right_s<=.25+10*(row.block+1)
            ix=(t>=row.left_s-(window//2+1)/60)&(t<=row.right_s+(window//2+1)/60);assert not (rm|pm)[ix].any()
            ss=s[(s.block==row.block)&(s.cycle0==row.cycle0)&(s.cycle1==row.cycle1)];rr=rs[(rs.block==row.block)&(rs.cycle0==row.cycle0)&(rs.cycle1==row.cycle1)]
            verified.append(verify_cycle(row,ss,rr,raw_t,raw_v,t,smooth))
        calc=pd.DataFrame(verified);assert len(calc)==len(d)
        sensitivity=pd.read_csv(geo/f'{rid}_geometry_same_cycle_sensitivity.csv');assert report[rid]['same_cycle_sensitivity_n']>0
        model=pd.read_csv(base/f'{rid}_modelled_ppi.csv');assert set(model.origin)<={'modelled_not_measured'}
        for row in model.itertuples():
            assert q.start_s.iloc[0]<=row.start_s<row.end_s<=q.end_s.iloc[-1]
            assert not ((q.start_s<row.end_s-ATOL)&(q.end_s>row.start_s+ATOL)).any();close(row.ppi_ms,1000*(row.end_s-row.start_s))
        # Negative tests: no modelled or unlabelled rows may enter the observed aggregator.
        for bad in [q.assign(origin='modelled_not_measured'),q.drop(columns='origin')]:
            try:stats(bad,'consensus')
            except ValueError:pass
            else:raise AssertionError('provenance guard failed')
        features={}
        for k in TIMING:
            vals=[float(old['observed_method_comparison'][m][k]) for m in ('adaptive','color','consensus')];features[k]=dict(candidate=v[k],unit=UNITS[k],method_range=[min(vals),max(vals)],source='paired_observed_intervals_consensus',status='conditional_observed' if k in TIMING[:2] else 'method_sensitive_observed_prv_not_minute',range_kind='same_intervals_adaptive_color_consensus_not_confidence_interval')
        for k in FIELDS:
            value=float(calc[k].median());close(value,report[rid]['features'][k]);vals=[float(x) for x in sensitivity[k]]+[value,float(old['features'][k]['candidate'])];features[k]=dict(candidate=value,unit=UNITS[k],method_range=[min(vals),max(vals)],cycle_p10_p90=[float(calc[k].quantile(.1)),float(calc[k].quantile(.9))],source='observed_coherent_cycles_original_pts_raw_and_sg'+str(window),status='descriptive_optical_morphology_method_sensitive' if k in FIELDS[:5] else 'descriptive_optical_only',range_kind='same_cycle_smoothing_variants_plus_previous_estimate_not_confidence_interval')
        assert set(features)==set(UNITS) and all(np.isfinite(vv['candidate']) for vv in features.values())
        for k,z in features.items():
            z['physiological_validation']='not_performed';z['value_for_main_experiment']=None;z['previous_v05_candidate']=float(old['features'][k]['candidate']);rows.append(dict(recording_id=rid,feature=k,**{kk:vv for kk,vv in z.items() if kk not in ('cycle_p10_p90','value_for_main_experiment')},method_min=z['method_range'][0],method_max=z['method_range'][1]))
        rec=dict(schema_version='0.7',recording_id=rid,approved_for_main_experiment=False,approved_for_pilot=False,approval_status='audited_local_candidate_pending_colab_and_protocol',origin_assumption='conditionally_physiological_not_independently_validated',manual_peak_annotation_required=False,modelled_values_in_features=False,minute_prv_available=False,accepted_blocks=sorted(map(int,q.block.unique())),window_s=[.25,60.25],observed=v,observed_coverage_pct=100*v['support_s']/60,observed_method_comparison=old['observed_method_comparison'],paired_cycles=len(paired),geometry_cycles=len(d),geometry_method={'savgol_window_frames':window,'degree':2,'boundary':'mean of two observed cycle boundaries','peak':'observed maximum near consensus anchor','fwhm':'connected lobe containing maximum','ac_dc':'AC of baseline-removed smooth optical curve divided by time-mean original raw optical code'},template_method={'shape':'peak-aligned pointwise trimmed mean (20% each tail); not timing', 'physical_template_fwhm_ms':report[rid]['trimmed_template_fwhm_ms']},features=features,limitations=['Conditional optical PPG, not ECG; no clinical diagnosis or independent physiological validation.','PRV is computed only within adjacent accepted intervals, not a continuous minute.','Common periodic nonphysiological artifact may pass quality gates.','Method sensitivity is not an instrumental uncertainty or confidence interval.','Camera optical amplitude is not blood flow. Modelled gaps are separate and do not enter these features.','SG may suppress genuine waveform details; slope and morphology method sensitive.'],source_sha256={str(p.relative_to(root)):sha(p) for p in (base/f'{rid}_observed_ppi.csv',geo/f'{rid}_geometry_cycles.csv',geo/f'{rid}_geometry_samples.csv',geo/f'{rid}_raw_cycle_samples.csv',geo/f'{rid}_phase_template.csv',geo/f'{rid}_physical_template.csv')})
        (out/f'{rid}_observed_features_v0.7.json').write_text(json.dumps(rec,ensure_ascii=False,indent=2,allow_nan=False));model_data=json.loads((root/'final_v05'/f'{rid}_model_only.json').read_text());model_data['waveform_template']='20_percent_trimmed_mean_of_observed_peak_to_peak_relative_cycles';model_data['count_alternatives']='illustrative neighboring integer counts, not all plausible counts or a probability interval';(out/f'{rid}_model_only.json').write_text(json.dumps(model_data,ensure_ascii=False,indent=2,allow_nan=False))
        checks.append(dict(recording_id=rid,timing_features_verified=4,geometry_features_verified=9,verified_observed_ppi=len(q),verified_cycles=len(d),cycle_descriptor_checks=9*len(d),modelled_ppi_excluded=len(model),status='passed'))
    pd.DataFrame(rows).to_csv(out/'feature_comparison.csv',index=False);(out/'verification.json').write_text(json.dumps({'checks':checks,'baseline_csv_comparison_count':baseline_n,'main_release':False},indent=2));print(checks)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--reference',type=Path);a=p.parse_args();run(a.root,a.reference)
