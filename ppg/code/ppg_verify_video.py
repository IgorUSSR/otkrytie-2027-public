"""Verify exact originals and every per-frame CSV, fail closed for a mismatching cohort."""
from pathlib import Path
import argparse,hashlib,json
import numpy as np,pandas as pd
EXPECTED={'A':('54b71d8809f726cb7ee1a599fa73a808d5d7a74ce93f6f62f2302a9dbf6da27c',3912),'B':('10ac66e3c12ed43e094933d07acd36e15178395121c96e58baa2aeedee644c50',5040)}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def originals(a,b):
    for case,p in [('A',a),('B',b)]:
        if sha(p)!=EXPECTED[case][0]:raise ValueError(f'Original {case} SHA-256 mismatch; do not substitute a different recording')
def run(root,a,b):
    originals(a,b);rows=[]
    for case,(h,n) in EXPECTED.items():
        ref=None
        for folder in ('AB_SDR_pilot','AB_SDR_native'):
            r=root/folder;meta=json.loads((r/'decode_summary.json').read_text())[case]
            assert meta['source_sha256']==h and meta['decoded_frames']==n and meta['window_frames']==3595 and meta['gaps']==0
            assert [meta[k] for k in ('width','height','pix_fmt','color_range','color_space','color_transfer','color_primaries')]==[1920,1080,'yuv420p','tv','bt709','bt709','bt709']
            for suf in ('','_roi256','_roi768'):
                full=pd.read_csv(r/f'{case}_rgb_full{suf}.csv');win=pd.read_csv(r/f'{case}_rgb_60s{suf}.csv');assert len(full)==n and len(win)==3595
                assert np.array_equal(full.frame,np.arange(n));assert np.all(np.diff(full.pts)>0);assert np.all(np.diff(full.time_s)>0);assert np.allclose(full.time_s,(full.pts-full.pts.iloc[0])/600,atol=1e-12,rtol=0)
                window=(full.time_s>=.25)&(full.time_s<60.25);assert np.array_equal(window,full.in_window);pd.testing.assert_frame_equal(full.loc[window].reset_index(drop=True),win,check_exact=False,rtol=1e-10,atol=1e-12)
                if ref is None:ref=full[['frame','pts','time_s']]
                pd.testing.assert_frame_equal(ref,full[['frame','pts','time_s']],check_exact=True)
                # First-frame delta is undefined; every other optical value is finite and bounded.
                for col in full.columns:
                    if col in ('frame','pts','time_s','in_window'):continue
                    v=full[col].iloc[1:] if col.endswith('_delta') else full[col];assert np.isfinite(v).all() and (v>=0).all() and (v<=1.00001).all()
                rows.append(dict(case=case,folder=folder,roi=suf or '512',frames=n,window_frames=len(win),pts='verified',status='passed'))
        assert (root/'ppg_spatial_run'/f'{case}.rgb').stat().st_size==n*32*32*6
    (root/'video_audit.json').write_text(json.dumps(rows,indent=2));print(f'{len(rows)} full/window per-frame pairs verified; original SHA, PTS and spatial byte counts passed')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('a',type=Path);p.add_argument('b',type=Path);x=p.parse_args();run(x.root,x.a,x.b)
