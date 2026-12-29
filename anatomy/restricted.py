import sys
import numpy as np,pandas as pd,zipfile,os,time
from numba import njit
from analyze import pay,D,ROOT
@njit
def restricted(p2,m,pay):
 n=5**m;k=n//5;f=3*(n-1)//4
 trans=np.empty((n,5),np.int64);rew=np.empty((n,5))
 for h in range(n):
  for a in range(5):
   mid=a*k+h//5;b=p2[mid]
   trans[h,a]=b*k+mid//5;rew[h,a]=pay[a,h//k]+D*pay[a,b]
 seen=np.full(n,-1,np.int64);tt=np.zeros(n,np.int64);vv=np.zeros(n); pol=np.zeros(5,np.int64);best=2.5;bestidx=-1
 for idx in range(3125):
  q=idx
  for j in range(4,-1,-1):pol[j]=q%5;q//=5
  # policies that keep 3 at state 3 cannot depart from focal path
  if pol[3]==3:continue
  h=f;t=0;v=0.;disc=1.
  while seen[h]!=idx:
   seen[h]=idx;tt[h]=t;vv[h]=v
   a=pol[h//k];v+=disc*rew[h,a];disc*=D*D;t+=1;h=trans[h,a]
  cycle=v-vv[h];factor=(D*D)**(t-tt[h]);v+=cycle*factor/(1-factor)
  if v>best:best=v;bestidx=idx
 return best-2.5,bestidx
if __name__=='__main__':
 z=zipfile.ZipFile(sys.argv[1] if len(sys.argv)>1 else os.path.join(ROOT,'Anatomy-Q-100M.zip'));d=pd.read_csv(z.open('mapping.csv'));out=[];start=time.time()
 for ix,r in enumerate(d.itertuples(index=False)):
  m=int(r.m2);p2=np.loadtxt(z.open(r.Q2),delimiter=',',skiprows=1).argmax(1);v,k=restricted(p2,m,pay);out.append((m,r.seed,v,k))
  if (ix+1)%500==0:print(ix+1,round(time.time()-start,1),flush=True)
 pd.DataFrame(out,columns=['m','seed','BR1_stationary','BR1_stationary_policy_index']).to_csv(ROOT+'/restricted_results.csv',index=False)
