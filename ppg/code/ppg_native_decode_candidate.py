# Candidate native code decoder for SDR. Y/Cb/Cr aliases R/G/B only for reuse of diagnostic functions; not RGB.
from pathlib import Path
from fractions import Fraction
import numpy as np, pandas as pd, subprocess, re, json, hashlib, argparse
ROI,SAMPLE=768,192
ROI_SIZES=(256,512,768)
START, END=.25,60.25
parser=argparse.ArgumentParser()
parser.add_argument('a',type=Path);parser.add_argument('b',type=Path);parser.add_argument('out',type=Path)
args=parser.parse_args()
OUT=args.out;OUT.mkdir(parents=True,exist_ok=True);WORK=OUT
videos={'A':args.a,'B':args.b}
def decode(case,v):
    keys='codec_name,width,height,pix_fmt,color_range,color_space,color_transfer,color_primaries,nb_frames'
    meta=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream='+keys,'-of','json',str(v)],text=True))['streams'][0]
    if (meta.get('width'),meta.get('height')) != (1920,1080): raise ValueError('unsupported dimensions')
    tags=tuple(meta.get(k) for k in ('codec_name','pix_fmt','color_range','color_space','color_transfer','color_primaries'))
    if tags == ('hevc','yuv420p10le','tv','bt2020nc','arib-std-b67','bt2020'): matrix='bt2020'
    elif tags[0] in ('h264','hevc') and tags[1:]==('yuv420p','tv','bt709','bt709','bt709'): matrix='bt709'
    else: raise ValueError(str(tags))
    if matrix!='bt709': raise ValueError('native candidate only supports 8-bit SDR')
    vf=f'crop={ROI}:{ROI}:(iw-{ROI})/2:(ih-{ROI})/2,scale={SAMPLE}:{SAMPLE}:flags=neighbor:in_range=tv:out_range=tv,format=yuv444p,showinfo=checksum=0'
    cmd=['ffmpeg','-hide_banner','-nostdin','-loglevel','info','-threads','4','-filter_threads','1','-noautorotate','-i',str(v),'-map','0:v:0','-an','-sn','-dn','-vf',vf,'-fps_mode','passthrough','-f','rawvideo','-']
    rows={r:[] for r in ROI_SIZES}; previous={r:None for r in ROI_SIZES}; size=SAMPLE*SAMPLE*3; log=WORK/f'{case}.log'
    with log.open('wb') as err:
        proc=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=err)
        try:
            while True:
                data=proc.stdout.read(size)
                if not data: break
                if len(data)!=size: raise ValueError('Неполный кадр')
                image=np.frombuffer(data,dtype=np.uint8).reshape(3,SAMPLE,SAMPLE).transpose(1,2,0).astype(np.float32)/255
                for r in ROI_SIZES:
                    side=r//4; offset=(SAMPLE-side)//2
                    x=image[offset:offset+side,offset:offset+side].reshape(-1,3)
                    prev=previous[r]
                    delta=np.abs(x-prev).mean(axis=0) if prev is not None else np.full(3,np.nan)
                    rows[r].append(np.r_[x.mean(axis=0,dtype=np.float64),x.std(axis=0,dtype=np.float64),(x<=np.array([16,16,16])/255).mean(axis=0),(x>=np.array([235,240,240])/255).mean(axis=0),delta]);previous[r]=x

        finally:
            proc.stdout.close();proc.wait()
        if proc.returncode: raise RuntimeError(f'{case}: FFmpeg error {proc.returncode}')
    pts=[]; tb=None
    for line in log.open(errors='replace'):
        if 'Parsed_showinfo' not in line: continue
        m=re.search(r'config in time_base:\s*(\d+/\d+)',line)
        if m: tb=Fraction(m.group(1))
        m=re.search(r'\bn:\s*(\d+)\s+pts:\s*(-?\d+)',line)
        if m:
            if int(m.group(1))!=len(pts): raise ValueError('Нарушена последовательность кадров')
            pts.append(int(m.group(2)))
    if tb is None or len(pts)!=len(rows[512]) or not pts: raise ValueError('Кадры и PTS не совпали')
    if meta.get('nb_frames') not in (None,'N/A') and len(rows[512])!=int(meta['nb_frames']): raise ValueError('Число кадров не совпало')
    t=(np.asarray(pts)-pts[0])*float(tb);dt=np.diff(t)
    if not np.all(dt>0) or t[-1]<END: raise ValueError('Непригодные PTS')
    for r in ROI_SIZES:
        df=pd.DataFrame(rows[r],columns=[f'{ch}_{m}' for m in ['mean','std','low','high','delta'] for ch in 'RGB']);df.insert(0,'time_s',t);df.insert(0,'pts',pts);df.insert(0,'frame',np.arange(len(t)));df['in_window']=(t>=START)&(t<END)
        suffix='' if r==512 else f'_roi{r}'
        df.to_csv(OUT/f'{case}_rgb_full{suffix}.csv',index=False);df[df.in_window].to_csv(OUT/f'{case}_rgb_60s{suffix}.csv',index=False)
        if r==512: central=df
    df=central
    meta.update(decoded_frames=len(t),window_frames=int(df.in_window.sum()),time_base=str(tb),median_dt_ms=float(np.median(dt)*1000),gaps=int((dt>1.5*np.median(dt)).sum()),roi_sizes=list(ROI_SIZES))
    print(case,meta,flush=True)
    return df,meta
records={}; metadata={}
for c,v in videos.items(): records[c],metadata[c]=decode(c,v)

for c,v in videos.items(): metadata[c]['source_sha256']=hashlib.sha256(v.read_bytes()).hexdigest()
(OUT/'decode_summary.json').write_text(json.dumps(metadata,indent=2))
