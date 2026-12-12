"""Summarize exploratory A/B optical features; no clinical release."""
from ppg_sdr_math_candidate import *
import argparse

def run(adaptive_dir,spatial_dir,out):
    out.mkdir(exist_ok=True,parents=True)
    a=pd.read_csv(adaptive_dir/'features.csv');f=pd.read_csv(spatial_dir/'features.csv');b=pd.read_csv(spatial_dir/'blocks.csv');rows=[];cases={}
    for case in 'AB':
        # Select peer by early block count, with deterministic tie order. Retrospective rule; not validation.
        z=b[(b.case==case)&(b.method=='baseline')&(b.block<2)];scores=z.groupby('peer').accepted.sum().to_dict();peer=max(('G','B','Cb'),key=lambda p:scores.get(p,0))
        if scores.get(peer,0)==0:raise ValueError('No early accepted pair')
        base=f[(f.case==case)&(f.method=='baseline')&(f.peer==peer)].iloc[0];prev=a[(a.case==case)&(a.roi==512)&(a.method=='adaptive')&(a.peer==peer)].iloc[0]
        for k in ['n_intervals','pulse_bpm','rmssd_ms','n_morph_cycles','ac_dc_pct_median']:assert np.isclose(base[k],prev[k],equal_nan=True)
        variants=f[(f.case==case)&(f.peer==peer)&f.method.isin(['baseline','baseline_color','baseline_color_quality','weighted','weighted_color','weighted_color_quality'])].copy()
        for _,r in variants.iterrows():rows.append(dict(case=case,peer=peer,method=r.method,accepted_blocks=r.accepted_blocks,heldout_blocks=r.heldout_blocks,n_intervals=r.n_intervals,pulse_bpm=r.pulse_bpm,rmssd_ms=r.rmssd_ms,sd_ppi_ms=r.sd_ppi_ms,rise_ms=r.rise_ms_median,fall_ms=r.fall_ms_median,fwhm_ms=r.fwhm_ms_median,amplitude=r.raw_range_code_median,ac_dc_pct=r.ac_dc_pct_median))
        fixed=a[(a.case==case)&(a.roi==512)&(a.method=='fixed')&(a.peer==peer)].iloc[0]
        same=variants[variants.blocks==base.blocks]; keys=['pulse_bpm','rmssd_ms','sd_ppi_ms','rise_ms_median','fall_ms_median','fwhm_ms_median','raw_range_code_median','ac_dc_pct_median']
        sensitivity={k:{'min':same[k].min(),'max':same[k].max()} for k in keys}
        cases[case]={'recording':{'window_s':[.25,60.25],'accepted_block_ids':[int(x) for x in str(base.blocks).split(',')],'block_duration_s':10,'valid_interval_support_s':base.interval_support_s,'valid_interval_count':int(base.n_intervals),'morphology_cycles':int(base.n_morph_cycles),'roi_px':512,'timing_channel':'R','control_channel':peer},'origin_status':'assumed_physiological_for_exploratory_research_not_independently_verified','pulse_rate':{'candidate_bpm':base.pulse_bpm,'status':'conditional_estimate_over_accepted_blocks' if base.accepted_blocks==6 else 'partial_estimate_not_full_minute'},'diagnostic_features_not_validated':{k:base[k] for k in ['ppi_mean_ms','rmssd_ms','sd_ppi_ms','rise_ms_median','fall_ms_median','fwhm_ms_median','slope_code_per_s_median','area_code_s_median','raw_range_code_median','ac_code_median','dc_code_median','ac_dc_pct_median']},'feature_status':{'PRV':'method_sensitive_not_validated','morphology':'candidate_optical_shape_not_validated','amplitude':'descriptive_optical_code_not_blood_flow'},'same_block_sensitivity':sensitivity,'fixed_filter_comparison':{k:fixed[k] for k in keys},'limitations':['common periodic artifacts may pass gates','no external reference','short recording and excluded intervals','RGB/Cb channels are not independent sensors','no clinical inference or between-person perfusion comparison']}
    df=pd.DataFrame(rows);df.to_csv(out/'method_comparison.csv',index=False)
    write_json(out/'conditional_research_features.json',{'approved_for_main_experiment':False,'scope':'exploratory research only; conditional origin assumption; expert and project acceptance pending','cases':cases})
    fig,ax=plt.subplots(figsize=(10,4.7),layout='constrained'); methods=['baseline','weighted','baseline_color_quality'];labels=['Адаптивный','Пространственный','Цветовое взвешивание'];x=np.arange(3)
    for i,case in enumerate('AB'):
        q=df[df.case==case].set_index('method').loc[methods];ax.bar(x+(i-.5)*.34,q.accepted_blocks,width=.34,label=case)
    ax.set_xticks(x,labels);ax.set_ylim(0,6.6);ax.set_ylabel('Принятые блоки из 6');ax.legend();ax.set_title('Сравнение методов на двух записях (численный контроль)');fig.savefig(out/'comparison.png',dpi=150);plt.close(fig)
    print(df.round(3).to_string(index=False)); print('candidate JSON written; no clinical release')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('adaptive',type=Path);p.add_argument('spatial',type=Path);p.add_argument('out',type=Path);a=p.parse_args();run(a.adaptive,a.spatial,a.out)
