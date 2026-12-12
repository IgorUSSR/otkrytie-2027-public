"""Candidate v0.5. Observed intervals and modelled gaps never mixed in primary results."""
from pathlib import Path
import argparse, json, zipfile, hashlib
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter, find_peaks
from scipy.optimize import linear_sum_assignment
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE_SHA='c3e8ff83d47e92c37c2141999a9b97928dc3c4be4f5a156c9b60aee3c7add86f'
FIELDS=['rise_ms','fall_ms','fwhm_ms','slope_code_per_s','area_code_s','raw_range_code','ac_code','dc_code','ac_dc_pct']
PHASE=np.linspace(0,1,101)

def match(a,b,tol=.12):
    a,b=np.asarray(a),np.asarray(b); n,m=len(a),len(b)
    if not n or not m:return []
    d=abs(a[:,None]-b[None,:]); c=np.full((n+m,n+m),1000.);c[:n,:m]=np.where(d<=tol,d,1000);c[:n,m:]=1;c[n:,:m]=1;c[n:,m:]=0
    i,j=linear_sum_assignment(c);return [(k,l) for k,l in zip(i,j) if k<n and l<m and d[k,l]<=tol]

def runs(q):
    # Contiguous observed intervals, same block and both original interval IDs consecutive.
    if q.empty:return []
    new=(q.block.diff()!=0)|(q.i0.diff()!=1)|(q.i1.diff()!=1)|(abs(q.start_s-q.end_s.shift())>1e-8)
    return [v for _,v in q.groupby(new.cumsum(),sort=False)]

def stats(q,key):
    if 'origin' not in q or not set(q.origin)<={'observed_consensus'}:raise ValueError('modelled rows forbidden in observed stats')
    p=q[key].to_numpy(); ds=np.concatenate([np.diff(r[key]) for r in runs(q)]) if len(q) else np.array([])
    return dict(n=len(p),support_s=float(p.sum()/1000),pulse_bpm=float(60000/p.mean()) if len(p) else None,ppi_mean_ms=float(p.mean()) if len(p) else None,rmssd_ms=float(np.sqrt(np.mean(ds**2))) if len(ds) else None,sd_ppi_ms=float(p.std(ddof=1)) if len(p)>1 else None,adjacent=len(ds))

def fill_gap(left,right,p0,p1):
    """Phase-consistent bounded model. Count inferred from local period, not measured.
    Linearly changing periods, normalized to the exact distance between anchors."""
    length=right-left; typical=(p0+p1)/2
    if not 0<length or not .285<=typical<=1.667:raise ValueError('bad anchors')
    n=max(1,int(np.floor(length/typical+.5)))
    def model(k):
        x=np.linspace(p0,p1,k);return x*length/x.sum()
    v=model(n); alternatives=[k for k in range(max(1,n-1),n+2) if np.all((model(k)>=1/3.5)&(model(k)<=1/.6))]
    if n not in alternatives:return None
    peaks=np.r_[left,left+np.cumsum(v)];peaks[-1]=right
    return peaks,alternatives

def gaps(q):
    rr=runs(q); rows=[]; intervals=[]
    for i,(l,r) in enumerate(zip(rr,rr[1:])):
        left=float(l.end_s.iloc[-1]);right=float(r.start_s.iloc[0]);
        if right-left<=1e-8:continue
        p0=float(l.consensus.tail(3).median()/1000);p1=float(r.consensus.head(3).median()/1000)
        z=fill_gap(left,right,p0,p1)
        row=dict(gap=i,start_s=left,end_s=right,duration_s=right-left,status='modelled' if z else 'unresolved',left_period_s=p0,right_period_s=p1)
        if z:
            p,alts=z;row.update(modelled_intervals=len(p)-1,modelled_internal_peaks=len(p)-2,alternative_counts=';'.join(map(str,alts)))
            intervals.extend(dict(gap=i,start_s=a,end_s=b,ppi_ms=1000*(b-a),origin='modelled_not_measured') for a,b in zip(p,p[1:]))
        rows.append(row)
    return pd.DataFrame(rows),pd.DataFrame(intervals,columns=['gap','start_s','end_s','ppi_ms','origin'])

def holdout(q,case):
    # Artificially remove consecutive known intervals, local anchors outside removed range.
    rows=[]
    for j,r in enumerate(runs(q)):
        a=r.consensus.to_numpy()/1000
        for k in (1,2,3,5,8,12,25):
            for i in range(2,len(a)-k-1):
                hidden=a[i:i+k];z=fill_gap(0,hidden.sum(),np.median(a[max(0,i-3):i]),np.median(a[i+k:i+k+3]))
                if z is None:continue
                p,_=z;pred=np.diff(p);true=np.r_[0,np.cumsum(hidden)]; mm=match(true[1:-1],p[1:-1]);same=len(pred)==k
                rows.append(dict(case=case,run=j,hidden_n=k,hidden_s=hidden.sum(),estimated_n=len(pred),count_correct=same,matched_hidden_peaks=len(mm),peak_mae_ms=np.mean([abs(true[1:-1][u]-p[1:-1][v])*1000 for u,v in mm]) if mm else None,ppi_mae_ms=np.mean(abs(pred-hidden))*1000 if same else None))
    return rows

def synthetic(out):
    rows=[]; fusion=[]; morph=[]
    for seed in range(40):
        rng=np.random.default_rng(20261207+seed); i=np.arange(100);a=.85+.055*np.sin(i*.65)+.018*rng.normal(size=len(i));p=np.r_[0,np.cumsum(a)]
        for corr in (0,.5,1):
            u=rng.normal(0,.02,len(p));v=corr*u+np.sqrt(1-corr*corr)*rng.normal(0,.02,len(p));v+=.008
            for name,x in [('adaptive',p+u),('color',p+v),('consensus',p+(u+v)/2)]:
                pp=np.diff(x);fusion.append(dict(seed=seed,correlation=corr,method=name,peak_rmse_ms=1000*np.sqrt(np.mean((x-p)**2)),rmssd_error_ms=1000*abs(np.sqrt(np.mean(np.diff(pp)**2))-np.sqrt(np.mean(np.diff(a)**2)))))
        for k in (1,2,3,5,10,20,40):
            for start in (10,30,50):
                h=a[start:start+k]; z=fill_gap(0,h.sum(),np.median(a[start-3:start]),np.median(a[start+k:start+k+3]));
                if z is None:continue
                pp=np.diff(z[0]); reconstructed=np.r_[a[:start],pp,a[start+k:]]
                obs=np.r_[np.diff(a[:start]),np.diff(a[start+k:])]
                true_rmssd=np.sqrt(np.mean(np.diff(a)**2))*1000
                rows.append(dict(seed=seed,hidden_n=k,hidden_s=h.sum(),estimated_n=len(pp),count_correct=len(pp)==k,rmssd_true_ms=true_rmssd,rmssd_observed_ms=np.sqrt(np.mean(obs**2))*1000,rmssd_reconstructed_ms=np.sqrt(np.mean(np.diff(reconstructed)**2))*1000,ppi_mae_ms=np.mean(abs(pp-h))*1000 if len(pp)==k else None))
        # Known asymmetric shape: no time-warp for width estimation. Compare noisy single and ensemble.
        t=np.linspace(0,1,121);shape=np.where(t<=.25,t/.25,(1-t)/.75);y=shape+(.12*rng.normal(size=(30,len(t))))
        for label,s in [('single',y[0]),('mean',y.mean(0)),('median',np.median(y,axis=0))]:morph.append(dict(seed=seed,method=label,shape_rmse=float(np.sqrt(np.mean((s-shape)**2)))))
    pd.DataFrame(rows).to_csv(out/'synthetic_gap_tests.csv',index=False);pd.DataFrame(fusion).to_csv(out/'synthetic_peak_fusion.csv',index=False);pd.DataFrame(morph).to_csv(out/'synthetic_template_tests.csv',index=False)
    assert np.allclose(fill_gap(0,3.2,.8,.8)[0],np.arange(5)*.8)
    assert len(match([0,.1,.2],[.1]))==1
    q=pd.DataFrame(dict(block=[0,0,1],i0=[0,1,0],i1=[0,1,0],start_s=[0,.8,10],end_s=[.8,1.65,10.7],consensus=[800,850,700],origin=['observed_consensus']*3));assert stats(q,'consensus')['adjacent']==1 and abs(stats(q,'consensus')['rmssd_ms']-50)<1e-9
    try:stats(q.assign(origin='modelled_not_measured'),'consensus')
    except ValueError:pass
    else:raise AssertionError('modelled rows accepted')

def read_input(root,name):
    return pd.read_csv(root.open(name) if isinstance(root,zipfile.ZipFile) else root/name)

def run(source,out):
    out.mkdir(parents=True,exist_ok=False)
    if source.is_file():
        if hashlib.sha256(source.read_bytes()).hexdigest()!=BASE_SHA:raise ValueError('unexpected v0.4 archive')
        root=zipfile.ZipFile(source)
    else:root=source
    ip=read_input(root,'AB_adaptive_results/intervals.csv');si=read_input(root,'ppg_spatial_run/results/intervals.csv');cy=read_input(root,'AB_adaptive_results/cycles.csv');sc=read_input(root,'ppg_spatial_run/results/cycles.csv');series=read_input(root,'ppg_spatial_run/results/series.csv')
    results=[];ho=[];fig,ax=plt.subplots(2,2,figsize=(13,7),layout='constrained'); wf,wax=plt.subplots(2,1,figsize=(14,6),layout='constrained')
    for i,(case,peer,rid) in enumerate([('A','B','A02'),('B','Cb','B04')]):
        a=ip.query('case==@case and peer==@peer and roi==512 and method=="adaptive" and valid');b=si.query('case==@case and peer==@peer and method=="baseline_color_quality" and valid');c=cy.query('case==@case and peer==@peer and roi==512 and method=="adaptive"');d=sc.query('case==@case and peer==@peer and method=="baseline_color_quality"')
        raw=read_input(root,f'AB_SDR_pilot/{case}_rgb_60s.csv');t=raw.time_s.to_numpy();g=.25+np.arange(3600)/60;g=g[(g>=t[0])&(g<=t[-1])];s=-savgol_filter(np.interp(g,t,raw.R_mean),5,2)
        pairs=[];waves=[];morph=[];timewaves=[];p2p=[]
        for block in sorted(set(a.block)&set(b.block)):
            x=a[a.block==block];y=b[b.block==block];p=np.unique(np.r_[x.start_s,x.end_s]);u=np.unique(np.r_[y.start_s,y.end_s]);mp={p[k]:u[l] for k,l in match(p,u)}
            for v in x.itertuples():
                if v.start_s not in mp or v.end_s not in mp:continue
                rr=y[(y.start_s==mp[v.start_s])&(y.end_s==mp[v.end_s])]
                if len(rr)!=1:continue
                w=rr.iloc[0];l=(v.start_s+w.start_s)/2;h=(v.end_s+w.end_s)/2;pairs.append(dict(block=block,i0=v.interval_id,i1=int(w.interval_id),start_s=l,end_s=h,adaptive=v.ppi_ms,color=w.ppi_ms,consensus=1000*(h-l),origin='observed_consensus'))
                z=np.interp(l+(h-l)*PHASE,g,s);z=z-(z[0]+PHASE*(z[-1]-z[0])) # peak-to-peak baseline, both ends zero
                p2p.append(z)
            x=c[c.block==block].reset_index(drop=True);y=d[d.block==block].reset_index(drop=True)
            def wave(r):
                p=int(np.argmin(abs(g-r.peak_s)));l=p-round(r.rise_ms*.06);h=p+round(r.fall_ms*.06);v=s[l:h+1]-np.linspace(s[l],s[h],h-l+1);assert abs(v[p-l]-r.ac_code)<1e-9
                return np.interp(PHASE,np.linspace(0,1,len(v)),v),g[l:h+1]-g[p],v
            for k,l in match(x.peak_s,y.peak_s):
                v,w=x.iloc[k],y.iloc[l];v0,t0,s0=wave(v);v1,t1,s1=wave(w);waves.append((v0+v1)/2);timewaves.append((t0,s0,t1,s1));morph.append(dict(block=block,cycle0=int(v.cycle_id),cycle1=int(w.cycle_id),**{f'{f}_{m}':val for f in FIELDS for m,val in [('adaptive',float(v[f])),('color',float(w[f])),('consensus',float((v[f]+w[f])/2))]}))
        q=pd.DataFrame(pairs).sort_values(['block','i0']);assert len(q)>0 and np.allclose(q.consensus,(q.adaptive+q.color)/2,atol=1e-8);m=pd.DataFrame(morph);q.to_csv(out/f'{rid}_observed_ppi.csv',index=False);m.to_csv(out/f'{rid}_paired_cycles.csv',index=False)
        ss={k:stats(q,k) for k in ('adaptive','color','consensus')};gm,gi=gaps(q);gm.to_csv(out/f'{rid}_gap_models.csv',index=False);gi.to_csv(out/f'{rid}_modelled_ppi.csv',index=False);ho+=holdout(q,rid)
        # Plot timing fusion: standardization on shared observed intervals, never for amplitude.
        ad=series.query('case==@case and peer==@peer and method=="baseline"');co=series.query('case==@case and peer==@peer and method=="baseline_color_quality"');assert np.allclose(ad.time_s,co.time_s)
        tt=ad.time_s.to_numpy();u=ad.timing.to_numpy();v=co.timing.to_numpy();good=np.zeros(len(tt),bool)
        for row in q.itertuples():good|=(tt>=row.start_s)&(tt<=row.end_s)
        good&=~(ad['mask'].to_numpy()|co['mask'].to_numpy()); assert good.any(); fused=.5*((u-u[good].mean())/u[good].std()+(v-v[good].mean())/v[good].std());pd.DataFrame(dict(time_s=tt,observed_support=good,adaptive_timing=u,color_timing=v,fused_standardized_timing=fused)).to_csv(out/f'{rid}_timing_fusion.csv',index=False)
        # Fused-wave detections are a diagnostic, not replacement of observed consensus.
        pk,_=find_peaks(fused,distance=max(1,int(.75*60*ss['consensus']['ppi_mean_ms']/1000)),prominence=.25*np.ptp(np.percentile(fused[good],[5,95])));pk=pk[good[pk]];obs=np.unique(np.r_[q.start_s,q.end_s]);fmatch=match(obs,tt[pk]);
        Y=np.asarray(waves);norm=Y/Y.max(1,keepdims=True);template=np.median(Y,0);pd.DataFrame(dict(phase=PHASE,mean=Y.mean(0),median=template,p10=np.quantile(Y,.1,axis=0),p90=np.quantile(Y,.9,axis=0),normalized_median=np.median(norm,0))).to_csv(out/f'{rid}_template.csv',index=False)
        lo=max(max(t0[0],t1[0]) for t0,s0,t1,s1 in timewaves);hi=min(min(t0[-1],t1[-1]) for t0,s0,t1,s1 in timewaves);grid=np.arange(np.ceil((lo-1e-9)*60),np.floor((hi+1e-9)*60)+1)/60;U=np.array([(np.interp(grid,t0,s0)+np.interp(grid,t1,s1))/2 for t0,s0,t1,s1 in timewaves]);median=np.median(U,0);p=int(np.argmax(median));half=median[p]/2;l=np.flatnonzero(median[:p]<half);h=np.flatnonzero(median[p+1:]<half)+p+1; width=None
        if len(l) and len(h):
            cross=lambda j:grid[j]+(half-median[j])*(grid[j+1]-grid[j])/(median[j+1]-median[j]);width=1000*(cross(h[0]-1)-cross(l[-1]))
        pd.DataFrame(dict(time_relative_s=grid,median=median,mean=U.mean(0))).to_csv(out/f'{rid}_unwarped_template.csv',index=False)
        values={}
        for f in ('pulse_bpm','ppi_mean_ms','rmssd_ms','sd_ppi_ms'):values[f]=dict(candidate=ss['consensus'][f],method_range=[min(ss[k][f] for k in ss),max(ss[k][f] for k in ss)],status='conditional_observed' if f in ('pulse_bpm','ppi_mean_ms') else 'method_sensitive_observed_prv_not_minute')
        for f in FIELDS:
            vals=[float(m[f+'_'+k].median()) for k in ('adaptive','color','consensus')];values[f]=dict(candidate=vals[2],method_range=[min(vals),max(vals)],cycle_p10_p90=[float(m[f+'_consensus'].quantile(.1)),float(m[f+'_consensus'].quantile(.9))],status='descriptive_optical_only' if f not in ('rise_ms','fall_ms','fwhm_ms','slope_code_per_s','area_code_s') else 'descriptive_optical_morphology_method_sensitive')
        # Reconstruction in peak-to-peak optical shape relative to its endpoint baseline; no measured DC or HRV.
        from scipy.stats import trim_mean
        P=np.asarray(p2p);ptemplate=trim_mean(P,.2,axis=0);pd.DataFrame(dict(phase=PHASE,trimmed_mean=ptemplate,median=np.median(P,axis=0),mean=P.mean(axis=0))).to_csv(out/f'{rid}_model_template.csv',index=False);timeline=[]
        for row in gi.itertuples():
            tt2=np.linspace(row.start_s,row.end_s,61);yy=np.interp(np.linspace(0,1,61),PHASE,ptemplate);timeline.extend(dict(time_s=x,relative_optical_model=y,gap=row.gap,origin='modelled_not_measured') for x,y in zip(tt2,yy))
        pd.DataFrame(timeline,columns=['time_s','relative_optical_model','gap','origin']).to_csv(out/f'{rid}_modelled_wave.csv',index=False)
        # Comparable endpoint-detrended optical wave on original time axis. Each segment plotted separately.
        observed_wave=[]
        for row in q.itertuples():
            x=np.linspace(row.start_s,row.end_s,61); y=np.interp(x,g,s); y=y-np.linspace(y[0],y[-1],len(y))
            observed_wave.extend(dict(time_s=a,relative_optical_observed=b,block=row.block,interval_id=row.i0,origin='observed_consensus') for a,b in zip(x,y))
            wax[i].plot(x,y,color='#377eb8',lw=.8)
        pd.DataFrame(observed_wave).to_csv(out/f'{rid}_observed_wave.csv',index=False)
        for row in gi.itertuples():
            x=np.linspace(row.start_s,row.end_s,61); y=np.interp(np.linspace(0,1,61),PHASE,ptemplate)
            wax[i].plot(x,y,color='#d95f02',ls='--',lw=.8)
        from matplotlib.lines import Line2D
        wax[i].legend(handles=[Line2D([0],[0],color='#377eb8',label='Наблюдаемые интервалы'),Line2D([0],[0],color='#d95f02',ls='--',label='Модель, не измерение')],loc='upper right')
        wax[i].set(title=f'{rid}: наблюдаемый сигнал и модель пропусков',xlabel='Исходное время, с',ylabel='Относительный оптический код',xlim=(.25,60.25))
        # Combined model metrics for sensitivity only; no extrapolation at either end.
        pfull=pd.concat([q[['start_s','end_s']].assign(ppi_ms=q.consensus,origin='observed_consensus'),gi[['start_s','end_s','ppi_ms','origin']]],ignore_index=True).sort_values('start_s');pfull.to_csv(out/f'{rid}_model_timeline.csv',index=False);pp=pfull.ppi_ms.to_numpy();mask=abs(pfull.start_s.to_numpy()[1:]-pfull.end_s.to_numpy()[:-1])<1e-8;dd=np.diff(pp)[mask];model=dict(n=len(pp),modelled_n=len(gi),covered_s=float(pp.sum()/1000),pulse_bpm=float(60000/pp.mean()),rmssd_ms=float(np.sqrt(np.mean(dd**2))) if len(dd) else None,sd_ppi_ms=float(pp.std(ddof=1)),status='model_only_not_measurement')
        record=dict(recording_id=rid,approved_for_main_experiment=False,accepted_blocks=sorted(map(int,q.block.unique())),observed=ss['consensus'],observed_method_comparison=ss,features=values,paired_cycles=len(m),template_fwhm_unwarped_ms=width,fused_wave_diagnostic=dict(observed_peaks=len(obs),detected_on_support=len(pk),matched=len(fmatch)),model=model,unobserved_edges_s=[float(q.start_s.iloc[0]-.25),float(60.25-q.end_s.iloc[-1])],limitations=['No independent physiological reference. Source assumed conditionally physiological.','All 13 candidates retained, method range is not confidence interval.','No reconstructed values used in observed statistics; PRV on contiguous accepted runs only, not minute PRV.','Optical amplitude is not blood flow.'])
        (out/f'{rid}_features_v0.6.json').write_text(json.dumps(record,ensure_ascii=False,indent=2,allow_nan=False));results.append(record)
        for w in norm:ax[i,0].plot(PHASE*100,w,color='gray',alpha=.12,lw=.6)
        ax[i,0].plot(PHASE*100,np.median(norm,0),label='Median',lw=2);ax[i,0].plot(PHASE*100,norm.mean(0),label='Mean');ax[i,0].set(title=f'{rid}: observed template ({len(m)} cycles)',xlabel='Phase (%)',ylabel='Normalized optical shape');ax[i,0].legend()
        for row in q.itertuples():ax[i,1].plot([row.start_s,row.end_s],[row.consensus,row.consensus],color='#377eb8',lw=2)
        for row in gi.itertuples():ax[i,1].plot([row.start_s,row.end_s],[row.ppi_ms,row.ppi_ms],color='#d95f02',lw=1,linestyle='--')
        ax[i,1].set(title=f'{rid}: observed (blue) / modelled (orange)',xlabel='Original time (s)',ylabel='PPI (ms)',xlim=(.25,60.25))
    pd.DataFrame(ho).to_csv(out/'observed_holdout_tests.csv',index=False);synthetic(out);fig.savefig(out/'consensus_reconstruction.png',dpi=150);plt.close(fig);wf.savefig(out/'observed_model_wave.png',dpi=150);plt.close(wf);(out/'summary.json').write_text(json.dumps(results,indent=2,ensure_ascii=False,allow_nan=False))
    print([(r['recording_id'],r['observed'],r['model'],r['fused_wave_diagnostic']) for r in results])

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('out',type=Path);a=p.parse_args();run(a.source,a.out)
