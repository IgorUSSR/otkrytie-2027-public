"""Synthetic controls for spatial weighted timing. No physiological reference."""
from ppg_spatial_fusion import *
import argparse

def main(out):
    t=START+np.arange(3600)/FS; rows=[]
    for mode in ('weak_pulse','independent_noise','common_periodic_artifact'):
        for seed in range(10):
            rng=np.random.default_rng(20261206+seed);x=.65+.004*rng.normal(size=(len(t),16)); m=np.zeros_like(x,dtype=bool)
            if mode=='weak_pulse':x-=np.linspace(.0005,.003,16)*np.cos(2*np.pi*1.2*t)[:,None]
            if mode=='common_periodic_artifact':x+=.004*np.cos(2*np.pi*1.1*t)[:,None]
            w,_,_,_=choose_weights(t,x,m)
            for method,ww in [('uniform',np.ones(16)/16),('weighted',w)]:
                y,mask=combine(x,m,ww);z=-adaptive(y)[0];passed=[];freq=[]
                for block in range(6):
                    d,_,_=detect(t,z,mask,block)
                    if d['local_pass']:passed.append(block);freq.append(d['candidate_hz']*60)
                rows.append(dict(mode=mode,seed=seed,method=method,accepted_blocks=len(passed),later_blocks=sum(b>=2 for b in passed),pulse_bpm=np.mean(freq) if freq else np.nan))
    d=pd.DataFrame(rows);d.to_csv(out/'spatial_controls.csv',index=False);print(d.groupby(['mode','method'])[['accepted_blocks','later_blocks','pulse_bpm']].mean().to_string())
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('out',type=Path);main(p.parse_args().out)
