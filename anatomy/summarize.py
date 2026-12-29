import numpy as np,pandas as pd,os
from scipy.stats import norm
ROOT=os.path.dirname(__file__);eps=1e-8
p=pd.read_csv(ROOT+'/seed_results.csv',dtype={'policy1':str,'policy2':str}).merge(pd.read_csv(ROOT+'/restricted_results.csv'),on=['m','seed'],validate='one_to_one')
for i in [1,2]:
 p[f'anycut{i}']=(p[[f'G{i}_{a}' for a in [0,1,2,4]]].max(axis=1)>eps).astype(int)
 p[f'brpos{i}']=(p[f'BR{i}']>eps).astype(int)
 p[f'recover{i}']=(p[f'K{i}_2']>=0).astype(int)
 p[f'Kmean{i}']=p[f'K{i}_2'].where(p[f'recover{i}']==1)
 p[f'cutpos{i}']=(p[f'G{i}_2']>eps).astype(int)
 p[f'cut1pos{i}']=(p[f'G{i}_1']>eps).astype(int)
p['stationarypos']=(p.BR1_stationary>eps).astype(int);p['global_basin']=(p.basin==1).astype(int)
assert (p.BR1+1e-8>=p.BR1_stationary).all()
assert (p.BR1+1e-8>=p[[f'G1_{a}' for a in [0,1,2,4]]].max(axis=1)).all()
assert (p.BR2+1e-8>=p[[f'G2_{a}' for a in [0,1,2,4]]].max(axis=1)).all()
p.to_csv(ROOT+'/seed_results_complete.csv',index=False)
metrics=['Kmean1','Kmean2','G1_2','G2_2','recover1','recover2','cutpos1','cut1pos1','anycut1','brpos1','stationarypos','anycut2','brpos2','BR1','BR1_stationary','basin','global_basin','dependence2']
rng=np.random.default_rng(20261223);w=rng.multinomial(1000,np.full(1000,.001),size=5000)
boot={};rows=[]
for m,x in p.groupby('m'):
 print('m',m,'n',len(x),'unique short',x.policy1.nunique(),'unique deep',x.policy2.nunique(),'modal',x.policy1.value_counts().index[0],x.policy1.value_counts().iloc[0]/len(x))
 for col in metrics:
  a=x.set_index('seed')[col].reindex(range(1,1001)).to_numpy(float);valid=np.isfinite(a)
  if not valid.any():continue
  b=(w@np.nan_to_num(a))/(w@valid.astype(float));boot[m,col]=b
  mean=np.nanmean(a);lo,hi=np.percentile(b,[2.5,97.5]); n=valid.sum();k=np.nansum(a)
  if col in ['recover1','recover2','cutpos1','cut1pos1','anycut1','brpos1','stationarypos','anycut2','brpos2','global_basin']:
   z=norm.ppf(.975);center=(mean+z*z/(2*n))/(1+z*z/n);half=z*np.sqrt(mean*(1-mean)/n+z*z/(4*n*n))/(1+z*z/n);wl=max(0,center-half);wh=min(1,center+half)
  else:wl=wh=np.nan
  rows.append([m,col,n,mean,lo,hi,wl,wh])
  print(f'{col:16s} {mean: .5f} [{lo:.5f},{hi:.5f}]',f'count={k:.0f} Wilson [{wl:.5f},{wh:.5f}]' if np.isfinite(wl) else '')
s=pd.DataFrame(rows,columns=['m','metric','n','estimate','bootstrap_lo','bootstrap_hi','wilson_lo','wilson_hi']);s.to_csv(ROOT+'/summary_statistics.csv',index=False)
contrasts=[]
for c in metrics:
 for a,b in [(1,5),(1,4),(2,5),(3,4),(4,5),(2,3)]:
  if (a,c) not in boot or (b,c) not in boot:continue
  diff=s.loc[(s.m==b)&(s.metric==c),'estimate'].iloc[0]-s.loc[(s.m==a)&(s.metric==c),'estimate'].iloc[0];lo,hi=np.percentile(boot[b,c]-boot[a,c],[2.5,97.5]);contrasts.append([a,b,c,diff,lo,hi])
pd.DataFrame(contrasts,columns=['from_m','to_m','metric','difference','bootstrap_lo','bootstrap_hi']).to_csv(ROOT+'/contrasts.csv',index=False)
print(pd.DataFrame(contrasts,columns=['from_m','to_m','metric','difference','bootstrap_lo','bootstrap_hi']).query('metric in ["Kmean1","Kmean2","G1_2","G2_2","brpos1","stationarypos"] and ((from_m==1 and to_m==5) or (from_m==4 and to_m==5))').to_string(index=False))
