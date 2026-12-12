"""Candidate optical morphology: physical time, coherent boundaries, robust template.
Independent of timing/PRV; all primary inputs are observed central red codes.
"""
from pathlib import Path
import argparse,json
import numpy as np,pandas as pd
from scipy.signal import savgol_filter
from scipy.integrate import trapezoid
from scipy.stats import trim_mean
from ppg_consensus_reconstruction import match,FIELDS,PHASE

FS=60

def geometry(t,raw,smooth,left,right,anchor,raw_t=None,raw_values=None):
    if not (t[0]<=left<anchor<right<=t[-1]):return None
    # Keep physical frame grid; boundary interpolation only within observed support.
    x=np.r_[left,t[(t>left+1e-9)&(t<right-1e-9)],right]
    if len(x)<7:return None
    y=np.interp(x,t,smooth);r=np.interp(x,t,raw)
    wave=y-np.interp(x,[left,right],[y[0],y[-1]])
    cand=np.flatnonzero((abs(x-anchor)<=.1000001)&(x>left)&(x<right))
    if not len(cand):return None
    j=cand[np.argmax(wave[cand])];ac=float(wave[j]);peak=x[j]
    if ac<=0 or np.argmax(wave)!=j:return None
    half=ac/2;above=wave>=half
    l=np.flatnonzero(~above[:j]);h=np.flatnonzero(~above[j+1:])+j+1
    if not len(l) or not len(h):return None
    li=l[-1];ri=h[0]-1
    def cross(k):return x[k]+(half-wave[k])*(x[k+1]-x[k])/(wave[k+1]-wave[k])
    # Raw optical descriptors are evaluated on original PTS where available, not on the smoothed waveform.
    raw_t=t if raw_t is None else raw_t;raw_values=raw if raw_values is None else raw_values
    if not raw_t[0]<=left<right<=raw_t[-1]:return None
    rx=np.r_[left,raw_t[(raw_t>left+1e-9)&(raw_t<right-1e-9)],right];rv=np.interp(rx,raw_t,raw_values)
    dc=float(trapezoid(rv,rx)/(right-left));width=1000*(cross(ri)-cross(li))
    if dc<=0 or width<=0:return None
    vals=dict(rise_ms=1000*(peak-left),fall_ms=1000*(right-peak),fwhm_ms=width,slope_code_per_s=float(np.max(np.diff(wave[:j+1])/np.diff(x[:j+1]))),area_code_s=float(trapezoid(np.maximum(wave,0),x)),raw_range_code=float(np.ptp(rv)),ac_code=ac,dc_code=dc,ac_dc_pct=100*ac/dc)
    return vals,x-peak,wave,int(np.sum(above[1:]!=above[:-1])),float(peak),float(left),float(right)

def legacy_geometry(t,raw,smooth,left,right,anchor):
    # The v0.4 per-cycle convention: timing peak and troughs snapped to the 60-Hz grid.
    l,p,r=[int(np.argmin(abs(t-v))) for v in (left,anchor,right)]
    if not l<p<r:return None
    x=t[l:r+1];v=smooth[l:r+1]-np.linspace(smooth[l],smooth[r],r-l+1);j=p-l;ac=v[j]
    if ac<=0 or abs(int(np.argmax(v))-j)>6:return None
    a=np.flatnonzero(v[:j]<ac/2);b=np.flatnonzero(v[j+1:]<ac/2)
    if not len(a) or not len(b):return None
    cross=lambda k:x[k]+(ac/2-v[k])*(x[k+1]-x[k])/(v[k+1]-v[k]);dc=raw[l:r+1].mean()
    return dict(rise_ms=(t[p]-t[l])*1000,fall_ms=(t[r]-t[p])*1000,fwhm_ms=1000*(cross(b[0]+j)-cross(a[-1])),slope_code_per_s=float(np.max(np.diff(v[:j+1])/np.diff(x[:j+1]))),area_code_s=float(trapezoid(np.maximum(v,0),x)),raw_range_code=float(np.ptp(raw[l:r+1])),ac_code=float(ac),dc_code=float(dc),ac_dc_pct=float(100*ac/dc))

def geometry_bench(out):
    # Known analytical asymmetric raised cosine pulses; boundary jitter and anchor error.
    rows=[];grid=np.arange(0,2,1/FS);tt=np.linspace(0,2,12001);truthfields=['rise_ms','fall_ms','fwhm_ms','slope_code_per_s','area_code_s','ac_code','dc_code','ac_dc_pct']
    for seed in range(120):
        rng=np.random.default_rng(2026120900+seed);left=.4;dur=(.45,.65,.85,1.1)[seed%4];right=left+dur;rise=(.25,.4)[seed%2]*dur;peak=left+rise;amp=.012;dc=.72
        def f(t):
            v=np.zeros(len(t));m=(t>=left)&(t<=peak);v[m]=.5*(1-np.cos(np.pi*(t[m]-left)/rise));m=(t>peak)&(t<=right);v[m]=.5*(1+np.cos(np.pi*(t[m]-peak)/(right-peak)));# A second smaller shoulder on the descending limb, continuous at the feet.
            if seed%3==0:
                z=(t-left)/dur;m=(z>rise/dur)&(z<1);v[m]+=.18*np.exp(-((z[m]-.72)/.075)**2)*np.sin(np.pi*z[m])**2
            return v
        base=f(grid)
        xx=np.linspace(left,right,5001);vv=amp*f(xx);j=int(np.argmax(vv));ac=vv[j];peak=xx[j];above=vv>=ac/2;l=np.flatnonzero(~above[:j])[-1];h=np.flatnonzero(~above[j+1:])[0]+j+1
        cross=lambda k:xx[k]+(ac/2-vv[k])*(xx[k+1]-xx[k])/(vv[k+1]-vv[k]);ref_dc=dc-trapezoid(vv,xx)/dur
        exact=dict(rise_ms=1000*(peak-left),fall_ms=1000*(right-peak),fwhm_ms=1000*(cross(h-1)-cross(l)),slope_code_per_s=float(np.max(np.diff(vv[:j+1])/np.diff(xx[:j+1]))),area_code_s=trapezoid(vv,xx),ac_code=ac,dc_code=ref_dc,ac_dc_pct=100*ac/ref_dc)
        for noise in (0,.05,.15,.3):
            # Same noisy observation and boundary perturbations for all candidate windows.
            raw=dc-amp*(base+noise*rng.normal(size=len(grid)))
            anchors=np.array([left,peak,right])+rng.normal(0,[.012,.035,.012],size=(2,3));l,p,h=anchors.mean(0)
            old=[legacy_geometry(grid,raw,-savgol_filter(raw,5,2),a,c,b) for a,b,c in anchors]
            row=dict(seed=seed,split='development' if seed<40 else ('holdout' if seed<80 else 'confirmation'),noise=noise,window=0,accepted=all(v is not None for v in old))
            if row['accepted']:
                for k in truthfields:row[k+'_relative_error']=abs(np.mean([v[k] for v in old])-exact[k])/abs(exact[k])
                row['combined_relative_error']=np.mean([row[k+'_relative_error'] for k in truthfields])
            rows.append(row)
            for w in (5,7,9,11):
                g=geometry(grid,raw,-savgol_filter(raw,w,2),l,h,p)
                row=dict(seed=seed,split='development' if seed<40 else ('holdout' if seed<80 else 'confirmation'),noise=noise,window=w,accepted=g is not None)
                if g:
                    for k in truthfields:row[k+'_relative_error']=abs(g[0][k]-exact[k])/abs(exact[k])
                    row['combined_relative_error']=np.mean([row[k+'_relative_error'] for k in truthfields])
                rows.append(row)
    df=pd.DataFrame(rows);df.to_csv(out/'geometry_benchmark.csv',index=False)
    # Select one window on development only; penalize failures, so no selective dropping.
    df['loss']=df.combined_relative_error.fillna(1.)
    agg=df.groupby(['split','window']).agg(accepted=('accepted','mean'),loss=('loss','mean')).reset_index();agg.to_csv(out/'geometry_benchmark_summary.csv',index=False)
    chosen=int(agg[(agg.split=='development')&(agg.window>0)].sort_values(['loss','window']).window.iloc[0]);return chosen,agg

def run(root,base,out):
    out.mkdir(parents=True,exist_ok=False);window,summary=geometry_bench(out);print(summary.to_string(index=False),flush=True)
    # Input methods selected by the pre-existing early-block quality rule, not by subject outcome.
    features=pd.read_csv(root/'ppg_spatial_run/final/method_comparison.csv');ip=pd.read_csv(root/'AB_adaptive_results/cycles.csv');sp=pd.read_csv(root/'ppg_spatial_run/results/cycles.csv')
    rows=[];reports={}
    for case,rid in [('A','A02'),('B','B04')]:
        peer=features[features.case==case].peer.unique();assert len(peer)==1;peer=peer[0]
        # For this exact two-recording cohort, preserve the v0.5 paired support; fail on inconsistency.
        expected={'A':'B','B':'Cb'}[case];assert peer==expected
        q=pd.read_csv(base/f'{rid}_observed_ppi.csv');paired=pd.read_csv(base/f'{rid}_paired_cycles.csv')
        rawdf=pd.read_csv(root/'AB_SDR_pilot'/f'{case}_rgb_60s.csv');t0=rawdf.time_s.to_numpy();t=.25+np.arange(3600)/FS;t=t[(t>=t0[0])&(t<=t0[-1])];raw=np.interp(t,t0,rawdf.R_mean);smooth=-savgol_filter(raw,window,2)
        # Verify the original full-cycle artifact masks through the original functions.
        from ppg_sdr_math_candidate import load_signal
        _,_,rm=load_signal(root/'AB_SDR_pilot'/f'{case}_rgb_60s.csv','R');_,_,pm=load_signal(root/('AB_SDR_native' if peer=='Cb' else 'AB_SDR_pilot')/f'{case}_rgb_60s.csv','G' if peer=='Cb' else peer)
        assert len(rm)==len(t)
        a=ip.query('case==@case and peer==@peer and roi==512 and method=="adaptive"');b=sp.query('case==@case and peer==@peer and method=="baseline_color_quality"')
        rr=[];waves=[];unwarped=[];sample_rows=[];raw_sample_rows=[];variant_rows=[]
        for z in paired.itertuples():
            x=a[(a.block==z.block)&(a.cycle_id==z.cycle0)].iloc[0];y=b[(b.block==z.block)&(b.cycle_id==z.cycle1)].iloc[0]
            l=np.mean([x.peak_s-x.rise_ms/1000,y.peak_s-y.rise_ms/1000]);h=np.mean([x.peak_s+x.fall_ms/1000,y.peak_s+y.fall_ms/1000]);p=(x.peak_s+y.peak_s)/2
            # No interpolation across an artefact or outside known frame support. Expand mask by SG half-width.
            k=(t>=l-(window//2+1)/FS)&(t<=h+(window//2+1)/FS)
            g=None if (rm|pm)[k].any() else geometry(t,raw,smooth,l,h,p,t0,rawdf.R_mean.to_numpy())
            for w in (5,7,9,11):
                k2=(t>=l-(w//2+1)/FS)&(t<=h+(w//2+1)/FS)
                gv=None if (rm|pm)[k2].any() else geometry(t,raw,-savgol_filter(raw,w,2),l,h,p,t0,rawdf.R_mean.to_numpy())
                vr=dict(block=int(z.block),cycle0=int(z.cycle0),cycle1=int(z.cycle1),window=w,accepted=gv is not None)
                if gv:vr.update(gv[0],half_height_crossings=gv[3])
                variant_rows.append(vr)
            row=dict(block=int(z.block),cycle0=int(z.cycle0),cycle1=int(z.cycle1),accepted=g is not None,origin='observed_optical_cycle')
            if g:
                vals,xx,yy,ncross,pk,l,h=g;row.update(vals,peak_s=pk,left_s=l,right_s=h,half_height_crossings=ncross)
                # Piecewise align peak (phase 0.4) for shape only, no physical durations taken from it.
                xp=np.where(PHASE<=.4,xx[0]*(1-PHASE/.4),xx[-1]*(PHASE-.4)/.6)
                waves.append(np.interp(xp,xx,yy)/vals['ac_code']);unwarped.append((xx,yy))
                raw_x=np.r_[l,t0[(t0>l+1e-9)&(t0<h-1e-9)],h];raw_y=np.interp(raw_x,t0,rawdf.R_mean)
                raw_sample_rows.extend(dict(block=int(z.block),cycle0=int(z.cycle0),cycle1=int(z.cycle1),time_s=float(tm),raw_code=float(v),origin='observed_optical_cycle') for tm,v in zip(raw_x,raw_y))
                sample_rows.extend(dict(block=int(z.block),cycle0=int(z.cycle0),cycle1=int(z.cycle1),time_s=float(tm),raw_code=float(v),baseline_removed_code=float(yv),origin='observed_optical_cycle') for tm,v,yv in zip(xx+pk,np.interp(xx+pk,t,raw),yy))
            rr.append(row)
        d=pd.DataFrame(rr);d.to_csv(out/f'{rid}_geometry_cycles.csv',index=False);valid=d[d.accepted].copy();assert len(valid)>=5
        pd.DataFrame(sample_rows).to_csv(out/f'{rid}_geometry_samples.csv',index=False)
        pd.DataFrame(raw_sample_rows).to_csv(out/f'{rid}_raw_cycle_samples.csv',index=False)
        variants=pd.DataFrame(variant_rows);variants.to_csv(out/f'{rid}_geometry_variants.csv',index=False)
        # Same-cycle sensitivity: keep only cycles accepted by every smoothing variant.
        ids=['block','cycle0','cycle1'];common=variants.groupby(ids).accepted.all();common=common[common].reset_index()[ids]
        variants=variants.merge(common,on=ids);assert len(common)>0
        vm=variants.groupby('window')[FIELDS].median();vm.to_csv(out/f'{rid}_geometry_same_cycle_sensitivity.csv')
        W=np.asarray(waves);primary=trim_mean(W,.2,axis=0);pd.DataFrame(dict(phase=PHASE,trimmed_mean=primary,mean=W.mean(0),median=np.median(W,0),p10=np.quantile(W,.1,axis=0),p90=np.quantile(W,.9,axis=0))).to_csv(out/f'{rid}_phase_template.csv',index=False)
        lo=max(x[0] for x,y in unwarped);hi=min(x[-1] for x,y in unwarped);grid=np.arange(np.ceil(lo*FS),np.floor(hi*FS)+1)/FS;assert len(grid)>4
        V=np.asarray([np.interp(grid,x,y) for x,y in unwarped]);u=trim_mean(V,.2,axis=0);pd.DataFrame(dict(time_relative_s=grid,trimmed_mean=u,mean=V.mean(0),median=np.median(V,0))).to_csv(out/f'{rid}_physical_template.csv',index=False)
        # Report FWHM only if both half-height crossings lie on common physical support.
        j=int(np.argmax(u));half=u[j]/2;l=np.flatnonzero(u[:j]<half);h=np.flatnonzero(u[j+1:]<half)+j+1;width=None
        if len(l) and len(h):
            cross=lambda k:grid[k]+(half-u[k])*(grid[k+1]-grid[k])/(u[k+1]-u[k]);width=1000*(cross(h[0]-1)-cross(l[-1]))
        reports[rid]=dict(window=window,paired_cycles=len(d),accepted_geometry_cycles=len(valid),same_cycle_sensitivity_n=len(common),ambiguous_half_height_cycles=int((valid.half_height_crossings>2).sum()),trimmed_template_fwhm_ms=width,features={f:float(valid[f].median()) for f in FIELDS})
        for f in FIELDS:rows.append(dict(recording_id=rid,feature=f,coherent_cycle_median=float(valid[f].median()),previous_pair_median=float(paired[f+'_consensus'].median()),p10=float(valid[f].quantile(.1)),p90=float(valid[f].quantile(.9))))
    from matplotlib import pyplot as plt
    fig,ax=plt.subplots(2,2,figsize=(11,7),layout='constrained')
    for i,rid in enumerate(('A02','B04')):
        a=pd.read_csv(out/f'{rid}_phase_template.csv');b=pd.read_csv(out/f'{rid}_physical_template.csv')
        x=100*a.phase.to_numpy();ax[i,0].fill_between(x,a.p10.to_numpy(),a.p90.to_numpy(),alpha=.18,label='10–90 percentile')
        for k in ('mean','median','trimmed_mean'):ax[i,0].plot(x,a[k],label=k,lw=2 if k=='trimmed_mean' else 1)
        ax[i,0].set(title=f'{rid}: aligned phase (shape only)',xlabel='Phase (%)',ylabel='Normalized optical shape');ax[i,0].legend(fontsize=8)
        for k in ('mean','median','trimmed_mean'):ax[i,1].plot(b.time_relative_s*1000,b[k],label=k,lw=2 if k=='trimmed_mean' else 1)
        ax[i,1].set(title=f'{rid}: physical-time common support',xlabel='Time from optical peak (ms)',ylabel='Baseline-removed optical code');ax[i,1].legend(fontsize=8)
    fig.savefig(out/'robust_templates.png',dpi=150);plt.close(fig)
    pd.DataFrame(rows).to_csv(out/'geometry_comparison.csv',index=False);(out/'geometry_summary.json').write_text(json.dumps(reports,indent=2,allow_nan=False));print(json.dumps(reports,indent=2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('base',type=Path);p.add_argument('out',type=Path);a=p.parse_args();run(a.root,a.base,a.out)
