"""Fixed 4x4 grid sampled from central 768x768 SDR ROI; frame data stays private."""
from pathlib import Path
import argparse, subprocess, hashlib, json
import numpy as np, pandas as pd

def decode(video, ref, out):
    video,ref,out=map(Path,(video,ref,out));out.parent.mkdir(parents=True,exist_ok=True)
    t=pd.read_csv(ref).time_s.to_numpy()
    meta=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=width,height,pix_fmt,color_range,color_space,color_transfer,color_primaries','-of','json',str(video)],text=True))['streams'][0]
    if tuple(meta.get(k) for k in ('width','height','pix_fmt','color_range','color_space','color_transfer','color_primaries'))!=(1920,1080,'yuv420p','tv','bt709','bt709','bt709'):raise ValueError(meta)
    pts=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries','frame=best_effort_timestamp_time','-of','json',str(video)],text=True))
    u=np.array([float(f['best_effort_timestamp_time']) for f in pts['frames']]);u-=u[0]
    assert len(u)==len(t) and np.max(np.abs(u-t))<2e-6 and np.all(np.diff(t)>0)
    vf='crop=768:768:(iw-768)/2:(ih-768)/2,scale=32:32:flags=neighbor:in_color_matrix=bt709:in_range=tv:out_range=pc,format=rgb48le'
    with out.with_suffix('.log').open('w') as log:
        subprocess.run(['ffmpeg','-y','-v','error','-threads','4','-filter_threads','1','-noautorotate','-i',str(video),'-map','0:v:0','-an','-sn','-dn','-vf',vf,'-fps_mode','passthrough','-f','rawvideo',str(out)],stderr=log,check=True)
    assert out.stat().st_size==len(t)*32*32*6
    print(dict(frames=len(t),source_sha256=hashlib.sha256(video.read_bytes()).hexdigest(),output_sha256=hashlib.sha256(out.read_bytes()).hexdigest()))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('video');p.add_argument('reference');p.add_argument('output');a=p.parse_args();decode(a.video,a.reference,a.output)
