import sys
sys.path.insert(0,'src')
from main import *
from scipy.stats import t
rows=[];extra=[]
for s in seeds:
 a=np.random.default_rng(s).uniform(-np.pi,np.pi,6)
 x,M=circuit(a);M-=np.outer(M@x.conj(),x)
 e,U=eigh(2*(M.conj()@M.T).real)
 assert (e>1e-10).sum()==2
 h=U[:,:4]@np.random.default_rng(30000+s).normal(size=4);h/=norm(h)
 R=rho(x)
 rows.append([s,norm(rho(unit(.3*J[2])@x)-R),norm(h@M),*[norm(rho(circuit(a+r*h)[0])-R) for r in [.01,.1,.25]],norm(rho(unit(.25*L[2])@x)-R)])
 rng=np.random.default_rng(8000+s)
 cal=prep(rng,32);test=prep(rng,128)
 rng.normal(size=(12,2));rng.normal(size=(3,2))
 A=rot(np.random.default_rng(44000+s).normal(size=(255,2)))
 for mode,d in [('full',255),('exchange',12)]:
  z=rng.normal(size=(100,d));z*=.25/norm(z,axis=1)[:,None]
  if d==12:z=z@Q.T
  f=unit(ham(z,G))@test.T
  for k in (1,2):
   U=A[:,:k];b=unit(ham(z@U@U.T,G))@test.T
   extra.append([s,mode,k,1-np.abs((f.conj()*b).sum(1)).mean()])
b=pd.DataFrame(rows,columns='seed collective null_derivative dist01 dist10 dist25 local'.split())
b.to_csv('results/boundary.csv',index=False);print(b.describe().loc[['min','max']].T)
r=pd.DataFrame(extra,columns=['seed','mode','k','AmbientRandom'])
a=pd.read_csv('results/shared.csv').query("split=='test'").pivot(index=['seed','mode','k'],columns='method',values='loss').reset_index().merge(r,validate='1:1')
a.to_csv('results/ablation.csv',index=False)
out=[]
for (mode,k),v in a.groupby(['mode','k']):
 for m,n in [('AmbientRandom','State'),('AmbientRandom','ExRandom'),('State','Exchange'),('ExRandom','Exchange'),('LogicRandom','Exchange')]:
  z=v[m]-v[n];u=z.mean();d=z.sem()*t.ppf(.975,19)
  out.append([mode,k,m,n,v[m].mean(),v[n].mean(),u,u-d,u+d])
p=pd.DataFrame(out,columns='mode k A B meanA meanB diff lo hi'.split());p.to_csv('results/contrasts.csv',index=False);print(p.query('k==2').to_string(index=False))
