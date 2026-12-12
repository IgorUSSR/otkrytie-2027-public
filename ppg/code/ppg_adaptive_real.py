"""Exploratory real-data adaptive filtering. Same gates and minute window for both cases.
No external reference, no physiological release. Inputs: RGB and native decoded CSV dirs.
"""
from ppg_sdr_math_candidate import *
import argparse
from itertools import product

def adaptive(x):
    z=filter_signal(x,'bp06_4')
    f,p=periodogram(z[60:-60],fs=FS,window='hann'); k=(f>=.6)&(f<=3.5)
    hz=float(f[k][np.argmax(p[k])]); lo=max(.45,hz*.65); hi=min(5.,hz*2.5)
    return sosfiltfilt(butter(3,[lo,hi],fs=FS,btype='bandpass',output='sos'),x),hz

def run(rgb,native,out):
    out.mkdir(parents=True,exist_ok=True); rows=[]; sums=[]; intervals=[]; cycles=[]
    for case,roi in product('AB',(256,512,768)):
        suffix='' if roi==512 else f'_roi{roi}'; name=f'{case}_rgb_60s{suffix}.csv'
        loaded={ch:load_signal(rgb/name,ch) for ch in 'RGB'};loaded['Cb']=load_signal(native/name,'G')
        t=loaded['R'][0]; assert all(np.array_equal(v[0],t) for v in loaded.values())
        for method in ('fixed','adaptive','adaptive_log'):
            data={}
            for ch,(_,raw,mask) in loaded.items():
                x=raw if method!='adaptive_log' or ch=='Cb' else np.log(np.maximum(raw,1e-6))
                if method=='fixed': y=filter_signal(x,'bp06_4'); center=np.nan
                else: y,center=adaptive(x)
                pol=1 if ch=='Cb' else -1; y*=pol
                data[ch]=(raw,mask,y,center,[detect(t,y,mask,b) for b in range(6)])
            # Same candidate pairs for both recordings, no optimization on physiological outcome.
            for peer in ('G','B','Cb'):
                r,rm,y,h,dr=data['R']; _,pm,z,j,dp=data[peer]; ip=[];cy=[]; passed=[]
                for b in range(6):
                    d,p,pt=dr[b];e,q,qt=dp[b]; agreement=match(pt,qt)
                    ok=d['local_pass'] and e['local_pass'] and abs(d['spectral_hz']-e['spectral_hz'])<=TH['max_frequency_disagreement_hz'] and agreement>=TH['min_peak_match']
                    key=dict(case=case,roi=roi,method=method,peer=peer,block=b)
                    rows.append({**key,'accepted':ok,'r_hz':d['spectral_hz'],'peer_hz':e['spectral_hz'],'r_reasons':d['reasons'],'peer_reasons':e['reasons'],'match':agreement,'r_mask_fraction':d['artifact_fraction'],'peer_mask_fraction':e['artifact_fraction'],'r_center':h,'peer_center':j})
                    if ok:
                        passed.append(b); a,c=cycles_for_block(t,r,y,rm|pm,p,pt,b,-1);ip+=a;cy+=c
                key=dict(case=case,roi=roi,method=method,peer=peer)
                sums.append({**key,**summarize(ip,cy,passed)});intervals.extend({**key,**v} for v in ip);cycles.extend({**key,**{k:v for k,v in c.items() if k!='shape'}} for c in cy)
    for name,tab in [('blocks',rows),('features',sums),('intervals',intervals),('cycles',cycles)]:pd.DataFrame(tab).to_csv(out/(name+'.csv'),index=False)
    write_json(out/'release.json',{'A':None,'B':None,'reason':'No independent physiological reference. Exploratory candidates only.'})
    print(pd.DataFrame(sums).query('roi==512')[['case','method','peer','accepted_blocks','n_intervals','pulse_bpm','rmssd_ms','sd_ppi_ms','n_morph_cycles','ac_dc_pct_median']].to_string(index=False))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('rgb',type=Path);p.add_argument('native',type=Path);p.add_argument('out',type=Path);a=p.parse_args();run(a.rgb,a.native,a.out)
