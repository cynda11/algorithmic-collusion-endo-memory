import sys
import numpy as np, pandas as pd, zipfile, os, time
from numba import njit
ROOT=os.path.dirname(__file__)
P=np.arange(5)/6
pay=np.where(P[:,None]<P[None,:],P[:,None]*(1-P[:,None]),np.where(P[:,None]==P[None,:],P[:,None]*(1-P[:,None])/2,0.))
D=.95
@njit
def graph(p1,p2,m):
 n=5**m;k=n//5;f=3*(n-1)//4
 succ=np.empty(2*n,np.int64);acts=np.empty(2*n,np.int64)
 for h in range(n):
  a=p1[h//k];b=p2[h];acts[h]=a;acts[n+h]=b
  succ[h]=n+a*k+h//5;succ[n+h]=b*k+h//5
 dist=np.full(2*n,-2,np.int64);dist[f]=0;dist[n+f]=0
 for j in range(2*n):
  if dist[j]!=-2:continue
  cur=j;length=0
  while dist[cur]==-2:
   dist[cur]=-3;length+=1;cur=succ[cur]
  d=dist[cur];cur=j
  for l in range(length):
   nxt=succ[cur];dist[cur]=d+length-l if d>=0 else -1;cur=nxt
 return succ,acts,dist
@njit
def replay(succ,acts,dist,m,i,a,pay):
 n=5**m;k=n//5;f=3*(n-1)//4
 v=pay[a,3]-.125;disc=D;cur=(1-i)*n+a*k+f//5
 lastbad=0;minprice=a;first=acts[cur];t=1
 visited=np.full(2*n,-1,np.int64);valat=np.zeros(2*n)
 while dist[cur]!=0:
  if visited[cur]>=0:
   c=visited[cur];cyc=v-valat[cur];v+=cyc*D**(t-c)/(1-D**(t-c));return -1,v,minprice,first
  visited[cur]=t;valat[cur]=v
  mover=cur//n;h=cur%n;b=acts[cur];q=h//k
  v+=disc*((pay[b,q] if mover==i else pay[q,b])-.125)
  if b!=3 or q!=3:lastbad=t
  if b<minprice:minprice=b
  disc*=D;cur=succ[cur];t+=1
 return lastbad+1,v,minprice,first
@njit
def audit(p1,p2,m,i,pay):
 n=5**m;k=n//5;f=3*(n-1)//4
 trans=np.empty((n,5),np.int64);rew=np.empty((n,5))
 for h in range(n):
  for a in range(5):
   mid=a*k+h//5;b=p2[mid] if i==0 else p1[mid//k]
   trans[h,a]=b*k+mid//5;rew[h,a]=pay[a,h//k]+D*pay[a,b]
 v=np.full(n,2.5);nv=np.empty(n)
 for it in range(1000):
  md=0.
  for h in range(n):
   best=-1e9
   for a in range(5):
    zz=rew[h,a]+D*D*v[trans[h,a]]
    if zz>best:best=zz
   nv[h]=best;md=max(md,abs(best-v[h]))
  v,nv=nv,v
  if md<1e-11:break
 return v[f]-2.5

def run():
 z=zipfile.ZipFile(sys.argv[1] if len(sys.argv)>1 else os.path.join(ROOT,'Anatomy-Q-100M.zip'));d=pd.read_csv(z.open('mapping.csv'));out=[];start=time.time()
 for ix,r in enumerate(d.itertuples(index=False)):
  m=int(r.m2);q1=np.loadtxt(z.open(r.Q1),delimiter=',',skiprows=1);q2=np.loadtxt(z.open(r.Q2),delimiter=',',skiprows=1)
  assert q1.shape==(5,5) and q2.shape==(5**m,5)
  p1=q1.argmax(1);p2=q2.argmax(1);assert p1[3]==3 and p2[3*(5**m-1)//4]==3
  ties1=(q1==q1.max(1,keepdims=True)).sum(1)>1;ties2=(q2==q2.max(1,keepdims=True)).sum(1)>1
  row={'m':m,'seed':r.seed,'tie1':int(ties1.sum()),'tie2':int(ties2.sum()),'near_tie1':int((np.sort(q1,axis=1)[:,-1]-np.sort(q1,axis=1)[:,-2]<1e-10).sum()),'near_tie2':int((np.sort(q2,axis=1)[:,-1]-np.sort(q2,axis=1)[:,-2]<1e-10).sum()),'policy1':''.join(map(str,p1)),'policy2':''.join(map(str,p2)),'qgap1':q1[3,3]-q1[3,2],'qgap2':q2[3*(5**m-1)//4,3]-q2[3*(5**m-1)//4,2]}
  if m>1:row['dependence2']=np.mean(np.ptp(p2.reshape(-1,5),axis=1)>0)
  succ,acts,dist=graph(p1,p2,m);row['basin']=np.mean(dist>=0);row['basin_max']=dist.max()
  for i in [0,1]:
   for a in [0,1,2,4]:
    K,g,mn,first=replay(succ,acts,dist,m,i,a,pay)
    row[f'K{i+1}_{a}']=K;row[f'G{i+1}_{a}']=g;row[f'min{i+1}_{a}']=mn;row[f'first{i+1}_{a}']=first
   row[f'BR{i+1}']=audit(p1,p2,m,i,pay)
  out.append(row)
  if (ix+1)%250==0:print(ix+1,m,round(time.time()-start,1),flush=True)
 pd.DataFrame(out).to_csv(ROOT+'/seed_results.csv',index=False);print('done',time.time()-start,flush=True)
if __name__=='__main__':run()
