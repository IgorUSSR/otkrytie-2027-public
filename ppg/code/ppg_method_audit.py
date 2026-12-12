"""Independent known-wave audit. No participant reference or adaptive tuning on A/B."""
from pathlib import Path
import argparse,json
import numpy as np,pandas as pd
from scipy.signal import savgol_filter
from scipy.integrate import trapezoid
from scipy.stats import trim_mean
from ppg_sdr_math_candidate import FS,START,TH,detect,filter_signal,cycles_for_block
from ppg_adaptive_real import adaptive
from ppg_consensus_reconstruction import match

METHODS=('fixed','adaptive','color_quality','consensus')

def true_wave(t,peaks,rise):
    # Adjacent feet at a fixed fraction between peaks; raised cosine, not clinical physiology.
    feet=peaks[:-1]+(1-rise)*np.diff(peaks)
    x=np.zeros(len(t))
    for i in range(1,len(peaks)-1):
        p=peaks[i];l=feet[i-1];r=feet[i]
        k=(t>=l)&(t<=p);x[k]=.5*(1-np.cos(np.pi*(t[k]-l)/(p-l)))
        k=(t>p)&(t<r);x[k]=.5*(1+np.cos(np.pi*(t[k]-p)/(r-p)))
    return x

def timing_bench(out):
    rows=[];t=START+np.arange(3600)/FS
    for seed in range(24):
      for bpm in (54,78,108):
       for noise,cor,peer_factor,delay_ms in ((.05,0,1,0),(.15,0,1,0),(.15,.7,1,0),(.15,1,1,0),(.35,.7,1,0),(.15,0,3,0),(.15,0,.33,0),(.15,.7,1,30),(.15,.7,1,-30)):
        rng=np.random.default_rng(2026120700+seed+100*bpm);ii=np.arange(150);ppi=60/bpm*(1+.045*np.sin(ii*.47)+.02*rng.normal(size=len(ii)));p=-3+np.r_[0,np.cumsum(ppi)];wave=true_wave(t,p,.3 if seed%2 else .42)
        n=rng.normal(size=len(t));e=rng.normal(size=len(t)); drift=.12*np.sin(2*np.pi*.17*t)
        r=.75-.012*(wave+noise*n+drift);peer=.40-.006*(true_wave(t,p+delay_ms/1000,.3 if seed%2 else .42)+noise*peer_factor*(cor*n+np.sqrt(1-cor**2)*e)+drift)
        mask=np.zeros(len(t),bool);z=-adaptive(r)[0];u=-adaptive(peer)[0];f=-filter_signal(r,'bp06_4');k=t<START+20
        def quality(v):
            ds=[detect(t[k],v[k],mask[k],b)[0] for b in (0,1)];return np.mean([d['concentration']*max(d['acf'],0)*(1-d['artifact_fraction']) for d in ds])
        a,b=quality(z),quality(u);c=(a*z/z[k].std()+b*u/u[k].std())/(a+b)
        for block in range(6):
            # Count failures separately. Compare timings on the identical matched true peaks.
            res={n:detect(t,v,mask,block) for n,v in [('fixed',f),('adaptive',z),('color_quality',c),('peer',u)]}
            lo=START+10*block+.5;hi=START+10*(block+1)-.5;truth=p[(p>=lo+.12)&(p<hi-.12)]
            maps={n:{i:float(v[2][j]) for i,j in match(truth,v[2])} for n,v in res.items()}
            common=sorted(set.intersection(*(set(maps[n]) for n in ('fixed','adaptive','color_quality'))))
            gates={n:bool(res[n][0]['local_pass']) for n in res}
            peeragree=abs(res['adaptive'][0]['spectral_hz']-res['peer'][0]['spectral_hz'])<=TH['max_frequency_disagreement_hz'] and len(match(res['adaptive'][2],res['peer'][2]))>=TH['min_peak_match']*max(len(res['adaptive'][2]),len(res['peer'][2]))
            good=gates['adaptive'] and gates['peer'] and gates['color_quality'] and peeragree
            for name in METHODS:
                x=np.array([maps[name][i] if name!='consensus' else (maps['adaptive'][i]+maps['color_quality'][i])/2 for i in common]);y=truth[common];d=x-y
                consecutive=np.diff(common)==1;ix=np.flatnonzero(consecutive);adj=np.diff(ix)==1;xp=np.diff(x)[consecutive];yp=np.diff(y)[consecutive]
                rm=lambda z:np.sqrt(np.mean(np.diff(z)[adj]**2)) if adj.any() else np.nan
                rows.append(dict(seed=seed,split='development' if seed<8 else ('holdout' if seed<16 else 'confirmation'),bpm=bpm,noise=noise,correlation=cor,peer_factor=peer_factor,delay_ms=delay_ms,block=block,method=name,all_candidate_gates=good and gates['fixed'],n_true=len(truth),n_matched=len(common),peak_rmse_ms=1000*np.sqrt(np.mean(d*d)) if len(d) else np.nan,ppi_rmse_ms=1000*np.sqrt(np.mean((xp-yp)**2)) if len(xp) else np.nan,rmssd_abs_error_ms=1000*abs(rm(xp)-rm(yp)),hr_abs_error_bpm=abs(60/xp.mean()-60/yp.mean()) if len(xp) else np.nan))
    df=pd.DataFrame(rows);df.to_csv(out/'timing_wave_benchmark.csv',index=False)
    ok=df[df.all_candidate_gates];s=ok.groupby(['split','noise','correlation','peer_factor','delay_ms','method'])[['peak_rmse_ms','ppi_rmse_ms','rmssd_abs_error_ms','hr_abs_error_bpm']].mean().reset_index();s.to_csv(out/'timing_benchmark_summary.csv',index=False)
    return s

def template_bench(out):
    rows=[];t=np.linspace(0,1,121)
    for seed in range(120):
      rng=np.random.default_rng(2026120800+seed);rise=.27+.12*(seed%3)/2
      truth=np.where(t<=rise,.5*(1-np.cos(np.pi*t/rise)),.5*(1+np.cos(np.pi*(t-rise)/(1-rise))))
      for fraction in (0,.1,.25):
        y=truth+.12*rng.normal(size=(30,len(t)))
        # Whole-cycle artifacts have coherent, not independent point noise.
        for i in range(round(30*fraction)):
            y[i]+=rng.choice([-1,1])*rng.uniform(.5,1.3)*np.exp(-((t-rng.uniform(.25,.8))/.11)**2)
        for method,s in [('single',y[-1]),('mean',y.mean(0)),('median',np.median(y,0)),('trimmed_mean_20pct',trim_mean(y,.2,axis=0))]:
            rows.append(dict(seed=seed,split='development' if seed<40 else ('holdout' if seed<80 else 'confirmation'),contaminated_fraction=fraction,method=method,shape_rmse=np.sqrt(np.mean((s-truth)**2))))
    df=pd.DataFrame(rows);df.to_csv(out/'template_robust_benchmark.csv',index=False);s=df.groupby(['split','contaminated_fraction','method']).shape_rmse.mean().reset_index();s.to_csv(out/'template_benchmark_summary.csv',index=False);return s

def run(out):
    out.mkdir(parents=True,exist_ok=False)
    t=timing_bench(out);m=template_bench(out)
    # Frozen selection criteria: joint PPI and RMSSD error, and shape RMSE across contamination levels.
    a=t[t.split=='development'].groupby('method')[['ppi_rmse_ms','rmssd_abs_error_ms']].mean();a['selection_loss_ms']=a.sum(axis=1)
    b=m[m.split=='development'].groupby('method').shape_rmse.mean()
    timing=a.selection_loss_ms.idxmin();template=b.idxmin();assert timing=='consensus' and template=='trimmed_mean_20pct'
    (out/'selection.json').write_text(json.dumps({'timing':timing,'template':template,'timing_development_scores':a.selection_loss_ms.to_dict(),'template_development_scores':b.to_dict(),'scope':'conditional common matched peaks, not independent physiological accuracy; fixed choices selected before confirmation'},indent=2,allow_nan=False))
    print(t[t.split=='confirmation'].round(4).to_string(index=False));print(m[m.split=='confirmation'].round(5).to_string(index=False))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);run(p.parse_args().out)
