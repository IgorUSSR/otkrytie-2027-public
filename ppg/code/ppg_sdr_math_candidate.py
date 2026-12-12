# Исследовательские эвристики, не медицинские пороги. Код общий для 02 и 03.
from pathlib import Path
import hashlib, json, os, platform, tempfile
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import scipy
from scipy.signal import butter, sosfiltfilt, savgol_filter, periodogram, find_peaks
from scipy.ndimage import maximum_filter1d
from scipy.integrate import trapezoid
import matplotlib.pyplot as plt
FS=60; START=.25; LENGTH=60; BLOCK=10
METHODS=('bp06_4','bp05_5','detrend_lp4')
TH={'spectral_concentration':.35,'acf':.40,'max_cv':.20,'max_frequency_disagreement_hz':.15,'min_peaks':5,'max_artifact_fraction':.10,'min_peak_match':.8,'peak_tolerance_s':.12,'edge_guard_s':.5}

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def clean_json(obj):
    if isinstance(obj, dict): return {str(k):clean_json(v) for k,v in obj.items()}
    if isinstance(obj,(list,tuple)): return [clean_json(v) for v in obj]
    if isinstance(obj,(np.integer,np.floating)): obj=obj.item()
    if isinstance(obj,float) and not np.isfinite(obj): return None
    if isinstance(obj,np.bool_): return bool(obj)
    return obj

def write_json(path,obj): Path(path).write_text(json.dumps(clean_json(obj),ensure_ascii=False,indent=2,allow_nan=False))

def robust_limit(x):
    x=np.asarray(x); m=np.nanmedian(x); mad=np.nanmedian(np.abs(x-m)); return m+8*max(1.4826*mad,1e-8)

def load_signal(path,ch):
    d=pd.read_csv(path); t=d.time_s.to_numpy(); x=d[f'{ch}_mean'].to_numpy(); dt=np.diff(t)
    if len(t)<2 or not np.all(np.isfinite(t)) or not np.all(np.isfinite(x)) or np.any(dt<=0) or np.any(dt>1.5*np.median(dt)): raise ValueError('Недопустимый сигнал или разрыв временных меток')
    if t[0]<START-1e-6 or t[-1]>=START+LENGTH or t[-1]-t[0]<59.9: raise ValueError('Неверное минутное окно')
    # Равномерная сетка нужна только для цифрового фильтра. Не экстраполируем за исходные PTS.
    grid=np.arange(START,START+LENGTH,1/FS); grid=grid[(grid>=t[0])&(grid<=t[-1])]
    y=np.interp(grid,t,x); delta=d[f'{ch}_delta'].to_numpy(); diff=np.r_[0,np.abs(np.diff(x))]
    clip=(d[f'{ch}_low']+d[f'{ch}_high']).to_numpy(); bad=(delta>robust_limit(delta))|(diff>robust_limit(diff))|(clip>.01)
    # Интервалы вблизи скачка маркируем, не заменяем «хорошими» значениями.
    ix=np.clip(np.searchsorted(t,grid),1,len(t)-1); mask=bad[ix]|bad[ix-1]
    mask=maximum_filter1d(mask.astype(np.uint8),size=61)>0
    return grid,y,mask

def filter_signal(x,method):
    if method=='bp06_4': return sosfiltfilt(butter(3,[.6,4],btype='bandpass',fs=FS,output='sos'),x)
    if method=='bp05_5': return sosfiltfilt(butter(3,[.5,5],btype='bandpass',fs=FS,output='sos'),x)
    if method=='detrend_lp4':
        base=savgol_filter(x,151,2); return sosfiltfilt(butter(3,4,btype='lowpass',fs=FS,output='sos'),x-base)
    raise ValueError(method)

def refine_peaks(t,y,p):
    # Локальная парабола по трём точкам. Не увеличивает реальную частоту кадров.
    a=y[p-1]; b=y[p]; c=y[p+1]; den=a-2*b+c
    offset=np.divide(.5*(a-c),den,out=np.zeros_like(b),where=np.abs(den)>1e-15)
    return t[p]+np.clip(offset,-.5,.5)/FS

def detect(t,y,mask,block):
    lo=START+block*BLOCK; hi=lo+BLOCK
    idx=np.flatnonzero((t>=lo)&(t<hi)); z=y[idx]; tt=t[idx]; bad=mask[idx]
    f,p=periodogram(z,fs=FS,window='hann',detrend='linear'); band=(f>=.6)&(f<=3.5); wider=(f>=.3)&(f<=8)
    hz=float(f[band][np.argmax(p[band])]); concentration=float(p[wider&(abs(f-hz)<=.15)].sum()/max(p[wider].sum(),1e-30))
    w=z-z.mean(); ac=np.correlate(w,w,mode='full')[len(w)-1:]; ac=ac/max(ac[0],1e-30)
    lag0=FS/hz; lags=np.arange(max(1,int(.8*lag0)),min(len(ac),int(1.2*lag0)+1)); acf=float(ac[lags].max())
    prominence=max(.25*np.subtract(*np.percentile(z,[95,5])),1e-9)
    peaks,_=find_peaks(z,distance=max(1,int(FS*.75/hz)),prominence=prominence)
    peaks=peaks[(tt[peaks]>=lo+TH['edge_guard_s'])&(tt[peaks]<hi-TH['edge_guard_s'])]
    pt=refine_peaks(tt,z,peaks); pp=np.diff(pt)
    freq=float(1/np.median(pp)) if len(pp) else np.nan
    cv=float(np.std(pp,ddof=1)/np.mean(pp)) if len(pp)>1 else np.nan
    art=float(bad.mean()); reasons=[]
    if concentration<TH['spectral_concentration']: reasons.append('spectral_concentration')
    if acf<TH['acf']: reasons.append('acf')
    if art>TH['max_artifact_fraction']: reasons.append('artifact')
    if len(peaks)<TH['min_peaks']: reasons.append('few_peaks')
    if not np.isfinite(cv) or cv>TH['max_cv']: reasons.append('ppi_cv')
    if not np.isfinite(freq) or abs(hz-freq)>TH['max_frequency_disagreement_hz']: reasons.append('frequency_disagreement')
    return dict(block=block,start_s=lo,end_s=hi,spectral_hz=hz,concentration=concentration,acf=acf,artifact_fraction=art,peak_count=len(peaks),candidate_hz=freq,ppi_cv=cv,local_pass=not reasons,reasons=';'.join(reasons)),idx[peaks],pt

def match(a,b):
    if not len(a) or not len(b): return 0.
    a,b=np.sort(a),np.sort(b); i=j=n=0; tol=TH['peak_tolerance_s']
    while i<len(a) and j<len(b):
        if abs(a[i]-b[j])<=tol: n+=1; i+=1; j+=1
        elif a[i]<b[j]: i+=1
        else: j+=1
    return n/max(len(a),len(b))

def cycles_for_block(t,raw,filtered,mask,peaks,pt,block,polarity=-1):
    # Интервалы между соседними пиками внутри блока. Пропущенные/артефактные интервалы не соединяются.
    intervals=[]; cycles=[]
    for i in range(len(peaks)-1):
        a,b=peaks[i:i+2]; ppi=1000*(pt[i+1]-pt[i]); ok=not mask[a:b+1].any() and 1000/3.5<=ppi<=1000/.6
        intervals.append(dict(block=block,interval_id=i,start_s=pt[i],end_s=pt[i+1],ppi_ms=ppi,valid=ok))
    # Морфологическая копия: исходные коды сглаживаются 5-точечной квадратичной аппроксимацией.
    # Ориентация -raw (оптический минимум как кандидат систолического максимума).
    smooth=polarity*savgol_filter(raw,5,2)
    for i in range(1,len(peaks)-1):
        l=peaks[i-1]+int(np.argmin(filtered[peaks[i-1]:peaks[i]+1])); r=peaks[i]+int(np.argmin(filtered[peaks[i]:peaks[i+1]+1])); p=peaks[i]
        if not (l<p<r) or mask[l:r+1].any(): continue
        tt=t[l:r+1]; original=raw[l:r+1]; dc=float(np.mean(original)); raw_range=float(np.ptp(original))
        base=np.linspace(smooth[l],smooth[r],r-l+1); wave=smooth[l:r+1]-base; j=p-l; ac=float(wave[j])
        # Не подменяем ориентир морфологии максимумом шума. Максимум должен совпасть с пиком в пределах 100 мс.
        if ac<=0 or abs(int(np.argmax(wave))-j)>6: continue
        half=ac/2; left=np.flatnonzero(wave[:j]<half); right=np.flatnonzero(wave[j+1:]<half)
        if not len(left) or not len(right): continue
        li=left[-1]; ri=right[0]+j+1
        def cross(k): return float(tt[k]+(half-wave[k])*(tt[k+1]-tt[k])/(wave[k+1]-wave[k]))
        width=cross(ri-1)-cross(li)
        cycles.append(dict(block=block,cycle_id=i,peak_s=t[p],rise_ms=(t[p]-t[l])*1000,fall_ms=(t[r]-t[p])*1000,fwhm_ms=width*1000,slope_code_per_s=float(np.max(np.diff(wave[:j+1])/np.diff(tt[:j+1]))),area_code_s=float(trapezoid(np.maximum(wave,0),tt)),raw_range_code=raw_range,ac_code=ac,dc_code=dc,ac_dc_pct=100*ac/dc if dc>0 else np.nan,shape=np.interp(np.linspace(0,1,101),(tt-tt[0])/(tt[-1]-tt[0]),wave/ac).tolist()))
    return intervals,cycles

def summarize(intervals,cycles,blocks):
    valid=[r for r in intervals if r['valid']]; pp=np.array([r['ppi_ms'] for r in valid]); dif=[]
    for a,b in zip(valid,valid[1:]):
        if a['block']==b['block'] and b['interval_id']==a['interval_id']+1: dif.append(b['ppi_ms']-a['ppi_ms'])
    out=dict(accepted_blocks=len(blocks),n_intervals=len(pp),n_adjacent_differences=len(dif),interval_support_s=float(pp.sum()/1000),pulse_bpm=float(60000/pp.mean()) if len(pp) else None,ppi_mean_ms=float(pp.mean()) if len(pp) else None,ppi_median_ms=float(np.median(pp)) if len(pp) else None,rmssd_ms=float(np.sqrt(np.mean(np.square(dif)))) if dif else None,sd_ppi_ms=float(pp.std(ddof=1)) if len(pp)>1 else None,n_morph_cycles=len(cycles))
    for key in ['rise_ms','fall_ms','fwhm_ms','slope_code_per_s','area_code_s','raw_range_code','ac_code','dc_code','ac_dc_pct']:
        v=np.array([r[key] for r in cycles]);out[key+'_median']=float(np.median(v)) if len(v) else None;out[key+'_mean']=float(np.mean(v)) if len(v) else None;out[key+'_sd']=float(np.std(v,ddof=1)) if len(v)>1 else None
    return out

def evaluate(input_dir,case,roi,method,polarity=-1,primary='R'):
    suffix='' if roi==512 else f'_roi{roi}'; path=input_dir/f'{case}_rgb_60s{suffix}.csv'; channels={}
    for ch in 'RGB':
        t,x,mask=load_signal(path,ch); y=polarity*filter_signal(x,method); channels[ch]=(t,x,mask,y,[detect(t,y,mask,b) for b in range(6)])
    diag=[]; intervals=[]; cycles=[]; passed=[]
    for b in range(6):
        for ch,(t,x,mask,y,res) in channels.items():
            d,p,pt=res[b]; matches=[match(pt,other[4][b][2]) for c,other in channels.items() if c!=ch and other[4][b][0]['local_pass'] and abs(d['spectral_hz']-other[4][b][0]['spectral_hz'])<=TH['max_frequency_disagreement_hz']]
            best=max(matches,default=0.); accepted=bool(d['local_pass'] and best>=TH['min_peak_match']); diag.append(dict(case=case,roi=roi,method=method,polarity=polarity,channel=ch,**d,peak_match=best,accepted=accepted))
            if ch==primary and accepted:
                passed.append(b); a,z=cycles_for_block(t,x,y,mask,p,pt,b,polarity);intervals+=a;cycles+=z
    return diag,intervals,cycles,summarize(intervals,cycles,passed),channels

def synthetic_tests():
    t=START+np.arange(3600)/FS; y=np.cos(2*np.pi*1.2*t); mask=np.zeros(len(t),bool)
    d,p,pt=detect(t,y,mask,1); assert d['local_pass'] and abs(d['candidate_hz']-1.2)<.01
    d2,_,_=detect(t,y,np.ones(len(t),bool),1); assert not d2['local_pass']
    rows=[dict(block=0,interval_id=0,ppi_ms=800,valid=True),dict(block=0,interval_id=1,ppi_ms=850,valid=False),dict(block=0,interval_id=2,ppi_ms=900,valid=True),dict(block=0,interval_id=3,ppi_ms=920,valid=True),dict(block=1,interval_id=0,ppi_ms=700,valid=True)]
    s=summarize(rows,[],[0,1]); assert s['n_adjacent_differences']==1 and abs(s['rmssd_ms']-20)<1e-10
    # Сквозной положительный контроль на 60-секундном синтетическом RGB, 72 уд/мин.
    with tempfile.TemporaryDirectory() as tmp:
        f=Path(tmp); data={'time_s':t}
        for ch,dc,amp in [('R',.8,.01),('G',.4,.005),('B',.2,.0025)]:
            x=dc-amp*y; data.update({ch+'_mean':x,ch+'_delta':np.r_[0,np.abs(np.diff(x))],ch+'_low':np.zeros(len(t)),ch+'_high':np.zeros(len(t))})
        pd.DataFrame(data).to_csv(f/'S_rgb_60s.csv',index=False)
        ds,ip,cy,ss,_=evaluate(f,'S',512,METHODS[0]); assert ss['accepted_blocks']==6 and abs(ss['pulse_bpm']-72)<.5 and ss['rmssd_ms']<2 and ss['sd_ppi_ms']<2
        assert ss['n_morph_cycles']>10 and abs(ss['raw_range_code_median']-.02)<.002 and abs(ss['dc_code_median']-.8)<.002
        assert 1.8<ss['ac_dc_pct_median']<3.2 and 350<ss['fwhm_ms_median']<500
        rng=np.random.default_rng(42)
        for ch in 'RGB':
            x=.5+.005*rng.standard_normal(len(t));data[ch+'_mean']=x;data[ch+'_delta']=np.r_[0,np.abs(np.diff(x))]
        pd.DataFrame(data).to_csv(f/'N_rgb_60s.csv',index=False)
        _,_,_,ns,_=evaluate(f,'N',512,METHODS[0]);assert ns['accepted_blocks']==0 and ns['pulse_bpm'] is None
    return {'periodic_signal':True,'artifact_rejection':True,'no_bridge_rmssd':True,'synthetic_rgb_72_bpm':ss,'independent_noise_rejected':True}
if __name__ == '__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('input',type=Path);parser.add_argument('output',type=Path);args=parser.parse_args()
    INPUT=args.input;OUT=args.output;OUT.mkdir(parents=True,exist_ok=True)
    tests=synthetic_tests()
    assert match(np.array([0.,.1]),np.array([.05,.17]))==1.
    assert match(np.array([0.,.1,.2]),np.array([.1]))==1/3
    ds=[]; ss=[]; intervals=[]; cycles=[]
    for case in 'AB':
        for roi in [256,512,768]:
            for method in METHODS:
                for pol in [-1,1]:
                    for ch in 'RGB':
                        d,ip,cy,s,_=evaluate(INPUT,case,roi,method,pol,ch)
                        if ch=='R': ds.extend(d)
                        key=dict(case=case,roi=roi,method=method,polarity=pol,channel=ch)
                        ss.append({**key,**s})
                        intervals.extend({**key,**row} for row in ip)
                        cycles.extend({**key,**{k:v for k,v in row.items() if k!='shape'}} for row in cy)
    pd.DataFrame(ds).to_csv(OUT/'diagnostics.csv',index=False)
    pd.DataFrame(ss).to_csv(OUT/'candidate_features.csv',index=False)
    pd.DataFrame(intervals).to_csv(OUT/'candidate_intervals.csv',index=False)
    pd.DataFrame(cycles).to_csv(OUT/'candidate_cycles.csv',index=False)
    write_json(OUT/'tests.json',tests)
    # Separate diagnostic from physiological release. Without independent reference no release.
    write_json(OUT/'release_status.json',{c:{'physiological_origin':'not_independently_verified','features':None,'candidate_table':'candidate_features.csv'} for c in 'AB'})
    print(pd.DataFrame(ss).groupby(['case','channel']).accepted_blocks.agg(['max','median','sum']).to_string())
    print(pd.DataFrame(ss).query("roi==512 and method=='bp06_4' and polarity==-1")[[ 'case','channel','accepted_blocks','n_intervals','pulse_bpm','rmssd_ms','n_morph_cycles','ac_dc_pct_median']].to_string(index=False))
