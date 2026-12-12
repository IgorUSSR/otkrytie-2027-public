"""Reproducible diagnostic controls and same-block comparison. No medical release."""
from ppg_adaptive_real import *
import argparse

def run_checks(out):
    t=START+np.arange(3600)/FS;mask=np.zeros(len(t),bool);test=[]
    for mode in ['clean','independent_noise','common_periodic_artifact']:
     for seed in range(10):
      rng=np.random.default_rng(seed+61206); sig=np.cos(2*np.pi*1.2*(t-START)); x=.75-.01*sig; z=.35-.004*sig
      if mode=='independent_noise': x=.75+.002*rng.normal(size=len(t));z=.35+.002*rng.normal(size=len(t))
      if mode=='common_periodic_artifact': x=.75+.01*np.cos(2*np.pi*1.1*(t-START));z=.35+.004*np.cos(2*np.pi*1.1*(t-START))
      for method in ['fixed','adaptive']:
       y=-filter_signal(x,'bp06_4') if method=='fixed' else -adaptive(x)[0]; w=-filter_signal(z,'bp06_4') if method=='fixed' else -adaptive(z)[0]
       ip=[];passed=[]
       for b in range(6):
        a,pks,pt=detect(t,y,mask,b);c,qs,qt=detect(t,w,mask,b);ok=a['local_pass'] and c['local_pass'] and abs(a['spectral_hz']-c['spectral_hz'])<=TH['max_frequency_disagreement_hz'] and match(pt,qt)>=TH['min_peak_match']
        if ok: passed.append(b);i,_=cycles_for_block(t,x,y,mask,pks,pt,b,-1);ip+=i
       test.append(dict(mode=mode,seed=seed,method=method,**summarize(ip,[],passed)))
    f=pd.DataFrame(test);f.to_csv(out/'synthetic_checks.csv',index=False)
    assert (f.query("mode=='clean'").accepted_blocks==6).all()
    assert (f.query("mode=='independent_noise'").accepted_blocks==0).all()
    assert (f.query("mode=='common_periodic_artifact'").accepted_blocks==6).all()
    d=pd.read_csv(out/'intervals.csv'); rows=[]
    for m in ['fixed','adaptive','adaptive_log']:
        q=d.query("case=='B' and roi==512 and peer=='Cb' and method==@m and block in [4,5]")
        rows.append(dict(method=m,**summarize(q.to_dict('records'),[],[4,5])))
    pd.DataFrame(rows).to_csv(out/'same_blocks.csv',index=False)
    print(f.groupby(['mode','method'])[['accepted_blocks','pulse_bpm','rmssd_ms']].mean().to_string())
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);run_checks(p.parse_args().out)
