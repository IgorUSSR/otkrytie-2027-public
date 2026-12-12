"""Exploratory spatial/color fusion, fixed weights trained on first two blocks. No clinical validation."""
from ppg_sdr_math_candidate import *
from ppg_adaptive_real import adaptive
from itertools import product
import argparse

def tile_stats(rawfile, ref):
    d=pd.read_csv(ref); t=d.time_s.to_numpy(); x=np.memmap(rawfile,dtype='<u2',mode='r').reshape(-1,32,32,3); assert len(x)==len(t)
    x=np.asarray(x,dtype=np.float32).reshape(-1,4,8,4,8,3).transpose(0,1,3,2,4,5).reshape(-1,16,64,3)/65535
    means=x.mean(2,dtype=np.float64);clip=((x<=.001)|(x>=.999)).mean(2);delta=np.concatenate([np.zeros((1,16,3)),np.abs(np.diff(x,axis=0)).mean(2)])
    k=(t>=START)&(t<START+LENGTH);t=t[k]; means=means[k];clip=clip[k];delta=delta[k];grid=np.arange(START,START+LENGTH,1/FS);grid=grid[(grid>=t[0])&(grid<=t[-1])]
    signals=np.empty((len(grid),16,3)); masks=np.empty_like(signals,dtype=bool);ix=np.clip(np.searchsorted(t,grid),1,len(t)-1)
    for i,c in product(range(16),range(3)):
        v=means[:,i,c];diff=np.r_[0,np.abs(np.diff(v))];bad=(delta[:,i,c]>robust_limit(delta[:,i,c]))|(diff>robust_limit(diff))|(clip[:,i,c]>.01)
        signals[:,i,c]=np.interp(grid,t,v);masks[:,i,c]=maximum_filter1d((bad[ix]|bad[ix-1]).astype(np.uint8),size=61)>0
    return grid,signals,masks

def choose_weights(t,x,m):
    # Equal fixed rule for every channel and recording. Training uses first 20 seconds only.
    k=t<START+20; tt=t[k];scores=[];h=[]
    for i in range(16):
        y=-filter_signal(x[k,i],'bp06_4');q=[detect(tt,y,m[k,i],b)[0] for b in (0,1)]
        scores.append(np.mean([d['concentration']*max(d['acf'],0)*(1-d['artifact_fraction']) if d['artifact_fraction']<=TH['max_artifact_fraction'] else 0 for d in q]));h.append(np.median([d['spectral_hz'] for d in q]))
    scores=np.array(scores); h=np.array(h); eligible=scores>0
    if not eligible.any():return np.ones(16)/16,scores,h,'uniform_fallback'
    # Weighted majority frequency, independent of expected heart rate. No per-block selection.
    center=h[np.argmax([scores[np.abs(h-f)<=.15].sum() for f in h])]; scores[np.abs(h-center)>.15]=0
    return scores/scores.sum(),scores,h,'weighted'

def combine(x,m,w):
    raw=x@w; mask=(m@w)>0.10 # exploratory mask: flag if >10% of contributing weight is corrupted
    return raw,mask

def evaluate(t,raw,rm,z,zm,reference,refmask,case,method,peer):
    # raw is the unnormalized central red channel for morphology; z is candidate timing.
    ip=[];cy=[]; rows=[];passed=[]
    for b in range(6):
        d,p,pt=detect(t,z,rm,b);e,q,qt=detect(t,reference,refmask,b);a=match(pt,qt)
        ok=d['local_pass'] and e['local_pass'] and abs(d['spectral_hz']-e['spectral_hz'])<=TH['max_frequency_disagreement_hz'] and a>=TH['min_peak_match']
        rows.append(dict(case=case,method=method,peer=peer,block=b,accepted=ok,match=a,hz=d['spectral_hz'],peer_hz=e['spectral_hz'],reasons=d['reasons'],peer_reasons=e['reasons'],artifact=d['artifact_fraction']))
        if ok:
            passed.append(b); a,c=cycles_for_block(t,raw,z,rm|zm|refmask,p,pt,b,-1);ip+=a;cy+=c
    return rows,ip,cy,{**summarize(ip,cy,passed),'heldout_blocks':sum(b>=2 for b in passed),'blocks':','.join(map(str,passed))}

def main(root,out):
    out.mkdir(exist_ok=True,parents=True);allrows=[];allsummary=[];allweights=[];allip=[];allcy=[];allseries=[]
    for case in 'AB':
        t,x,m=tile_stats(root/f'{case}.rgb',root.parent/'AB_SDR_pilot'/f'{case}_rgb_full.csv')
        rdir=root.parent/'AB_SDR_pilot';ndir=root.parent/'AB_SDR_native'; base={c:load_signal(rdir/f'{case}_rgb_60s.csv',c) for c in 'RGB'};base['Cb']=load_signal(ndir/f'{case}_rgb_60s.csv','G'); assert all(np.array_equal(v[0],t) for v in base.values())
        raw=base['R'][1]; rawmask=base['R'][2]; variants={'baseline':{c:(v[1],v[2]) for c,v in base.items()}}
        for variant in ['uniform','weighted']:
            variants[variant]={}
            for i,c in enumerate('RGB'):
                w,score,h,status=choose_weights(t,x[:,:,i],m[:,:,i]);w=np.ones(16)/16 if variant=='uniform' else w
                variants[variant][c]=combine(x[:,:,i],m[:,:,i],w)
                for j in range(16):allweights.append(dict(case=case,variant=variant,channel=c,tile=j,weight=w[j],score=score[j],hz=h[j],status=status))
            variants[variant]['Cb']=(base['Cb'][1],base['Cb'][2])
        for variant,channels in variants.items():
            filtered={c:((1 if c=='Cb' else -1)*adaptive(v)[0],mask) for c,(v,mask) in channels.items()}
            for peer in ('G','B','Cb'):
                y,ym=filtered['R'];z,zm=filtered[peer]
                for fusion in (False,"equal","quality"):
                    # Color fusion is standardized timing only; pair must also pass original separate-channel check.
                    k=t<START+20; a=np.std(y[k]);b=np.std(z[k]);
                    if fusion and min(a,b)<1e-8:continue
                    if fusion=='quality':
                        def quality(v,mask):
                            q=[detect(t[k],v[k],mask[k],b)[0] for b in (0,1)]
                            return np.mean([d['concentration']*max(d['acf'],0)*(1-d['artifact_fraction']) for d in q])
                        wa,wb=quality(y,ym),quality(z,zm)
                        if wa+wb<=0:continue
                        wa,wb=wa/(wa+wb),wb/(wa+wb)
                    else: wa,wb=.5,.5
                    candidate=(wa*y/a+wb*z/b) if fusion else y; cm=ym|zm if fusion else ym
                    label=variant+('_color_quality' if fusion=='quality' else '_color' if fusion else '')
                    rows,ip,cy,s=evaluate(t,raw,cm, candidate,rawmask,z,zm,case,label,peer)
                    if fusion:
                        # Require original uncombined pair to pass too, and one-to-one peak agreement with red.
                        rr=[]; pp=[]; cc=[];accepted=[]
                        for row in rows:
                            block=row['block'];d,p,pt=detect(t,y,ym,block);e,q,qt=detect(t,z,zm,block);f,fp,ft=detect(t,candidate,cm,block)
                            ok=row['accepted'] and d['local_pass'] and e['local_pass'] and abs(d['spectral_hz']-e['spectral_hz'])<=TH['max_frequency_disagreement_hz'] and match(pt,qt)>=TH['min_peak_match'] and match(pt,ft)>=TH['min_peak_match'];row['accepted']=ok
                            if ok:accepted.append(block);i,j=cycles_for_block(t,raw,candidate,cm|rawmask,fp,ft,block,-1);pp+=i;cc+=j
                        ip,cy=pp,cc;s={**summarize(ip,cy,accepted),'heldout_blocks':sum(b>=2 for b in accepted),'blocks':','.join(map(str,accepted))}
                    key=dict(case=case,method=label,peer=peer);allrows+=rows;allsummary.append({**key,'weight_R_standardized':wa if fusion else 1.,'weight_peer_standardized':wb if fusion else 0.,**s});allip.extend({**key,**i} for i in ip);allcy.extend({**key,**{k:v for k,v in c.items() if k!='shape'}} for c in cy)
                    allseries.append(pd.DataFrame({**key,'time_s':t,'timing':candidate,'mask':cm}))
    for name,tab in [('blocks',allrows),('features',allsummary),('weights',allweights),('intervals',allip),('cycles',allcy)]:pd.DataFrame(tab).to_csv(out/(name+'.csv'),index=False)
    pd.concat(allseries).to_csv(out/'series.csv',index=False)
    print(pd.DataFrame(allsummary)[['case','method','peer','accepted_blocks','heldout_blocks','n_intervals','pulse_bpm','rmssd_ms','n_morph_cycles','ac_dc_pct_median']].round(3).to_string(index=False))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('out',type=Path);a=p.parse_args();main(a.root,a.out)
