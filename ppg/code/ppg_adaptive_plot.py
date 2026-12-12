"""Plot actual optical data and accepted blocks; no physiological validation."""
from ppg_adaptive_real import *
import argparse
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('rgb',type=Path);p.add_argument('out',type=Path);a=p.parse_args()
 d=pd.read_csv(a.out/'blocks.csv'); fig,ax=plt.subplots(2,1,figsize=(11,6),layout='constrained',sharex=True)
 for i,(case,peer) in enumerate([('A','B'),('B','Cb')]):
  t,x,m=load_signal(a.rgb/f'{case}_rgb_60s.csv','R'); z=-filter_signal(x,'bp06_4'); w=-adaptive(x)[0]
  ax[i].plot(t,z,label='Фиксированный фильтр',lw=.8);ax[i].plot(t,w,label='Адаптивный фильтр',lw=.9)
  for b in range(6):
   ok=bool(d.query('case==@case and roi==512 and peer==@peer and method=="adaptive" and block==@b').accepted.iloc[0]); lo=START+b*BLOCK;ax[i].axvline(lo,color='grey',lw=.5)
   if not ok: ax[i].axvspan(lo,lo+BLOCK,color='grey',alpha=.15)
  ax[i].set(title=f'Запись {case}: R, контроль по {peer}',ylabel='Оптический код (усл. ед.)');ax[i].legend(loc='upper right')
 ax[1].set_xlabel('Время, с');fig.suptitle('Оптическая пульсация: серым отмечены непринятые блоки адаптивного теста');fig.savefig(a.out/'adaptive_AB.png',dpi=150);plt.close(fig)
