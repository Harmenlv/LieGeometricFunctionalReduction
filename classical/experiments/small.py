import torch,sys,json
from pathlib import Path
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
import experiments.structure_ablation as a
from src.sensitivity_subspace import model_outputs
import experiments.cmapss_controlled as cm
import experiments.casp_extended as ca
import numpy as np,pandas as pd
from scipy.linalg import eigh,subspace_angles
from scipy.sparse.linalg import eigsh
def unpack(w,x):
 i=x.shape[1]*64
 return w[:i].reshape(64,-1),w[i:i+64],w[-65:-1],w[-1]
def val(w,x):
 A,b,c,d=unpack(w,x)
 return np.tanh(x@A.T+b)@c+d
def jac(w,x):
 A,b,c,d=unpack(w,x)
 h=np.tanh(x@A.T+b);u=(1-h*h)*c
 return np.c_[(u[:,:,None]*x[:,None,:]).reshape(len(x),-1),u,h,np.ones(len(x))]
def cov(w,x):
 J=jac(w,x)
 return J.T@J/len(x)
def top(C,k=6):
 l,v=eigsh(C,k,which='LA',v0=np.random.default_rng(7).normal(size=len(C)),tol=1e-10)
 return l[::-1],v[:,::-1]
def cap(C,V):return (V*(C@V)).sum()
def rms(x):return np.sqrt(np.mean(x*x))
def ix(x,n,s):return torch.randperm(len(x),generator=torch.Generator().manual_seed(s))[:n].numpy()
def path(w,x,p,z):
 h=z-p;A,b,c,d=unpack(w+p,x);T,u,v,e=unpack(h,x)
 q=x@T.T+u;t=np.linspace(0,1,41)[:,None,None]
 y=np.tanh(x@A.T+b+t*q)
 vel=((1-y*y)*q*(c+t*v)+y*v).sum(2)+e
 speed=np.sqrt((vel**2).mean(1))
 L=np.trapz(speed,dx=.025);L21=np.trapz(speed[::2],dx=.05)
 out=val(w+z,x);D=rms(out-val(w+p,x));A0=rms(jac(w,x)@h)
 # supremum of the second derivative, then RMS over examples
 H=rms((4/(3*np.sqrt(3))*q*q*np.maximum(abs(c),abs(c+v))+2*abs(q*v)).sum(1))
 return dict(D=D,A0=A0,L41=L,L21=L21,quad_bound=H/60,near=D<=1e-12+1e-8*rms(out))
def save():
 for name,r in rows.items():pd.DataFrame(r).to_csv(name+'.csv',index=False)
rows={n:[] for n in ['spectral_prediction','calibration_test_gap','independent','paths','tasks','anisotropic_prediction']}
for name,tag in [('CASP','casp'),('C-MAPSS','cmapss'),('MiniBooNE','miniboone')]:
 folder=root/'results'/(tag+'_v3')
 cfg=json.load(open(folder/'resolved_protocol.json'))
 model,data=a.load_problem(name,cfg)
 raw=pd.read_csv(folder/'direction_level_results.csv').query('k==5')
 cal=data['calibration'][0].numpy().astype(float)
 scale=ca.TARGET_SCALE if tag=='casp' else 1
 if tag=='cmapss':
  df=cm.load_training_frame(Path(cfg['data_dir']),cfg['subset'],cfg['rul_cap'])
  scale=cm.split_and_scale(df,2026)[1]
  ids=cm.split_engine_ids(df.unit.unique(),2026)['calibration']
  groups=df[df.unit.isin(ids)].unit.to_numpy()
  mask=np.isin(groups,np.random.default_rng(9182).permutation(ids)[:len(ids)//2])
  pool,ref=cal[mask],cal[~mask]
 else:
  order=ix(cal,len(cal),9182);pool,ref=cal[order[2048:]],cal[order[:2048]]
 print(name,len(pool),len(ref),scale,flush=True)
 assert len(pool)>=1024 and len(ref)>=2048
 for s in range(10):
  base=dict(dataset=name,seed=s)
  w=torch.load(folder/f'theta_seed_{s}.pt',map_location='cpu',weights_only=True).double().numpy()
  d=len(w);rng=np.random.default_rng(11900+s)
  x,y=[q.numpy().astype(float) for q in data['test']]
  xp=x[ix(x,128,60000+s)]
  ids=ix(x,1024,50000+s);x=x[ids];y=y[ids].ravel()
  z=rng.normal(size=d);z/=np.linalg.norm(z)
  assert rms(jac(w,x)@z-(val(w+1e-5*z,x)-val(w-1e-5*z,x))/2e-5)<1e-7
  assert np.max(abs(val(w,x)-model_outputs(model.double(),torch.tensor(w),torch.tensor(x)).numpy().ravel()))<1e-8
  C=cov(w,cal[ix(cal,512,40000+s)]);T=cov(w,x)
  l,V=top(C);V=V[:,:5];lt,_=top(T)
  for method in ['Spectral','Random Subspace']:
   b=raw[(raw.seed==s)&(raw.method==method)]
   assert len(b)==20
   def risk(A,v):return .01**2/d*(A.trace()-(v if method=='Spectral' else 5/d*A.trace()))
   pred=risk(C,sum(l[:5]));fixed=risk(T,cap(T,V))
   rows['spectral_prediction'].append(dict(**base,method=method,cal=pred,test_oracle=risk(T,sum(lt[:5])),test_fixed=fixed,linear=b.test_residual_energy.mean(),actual=(b.test_functional_rmse**2).mean()))
   rows['calibration_test_gap'].append(dict(**base,method=method,gap=fixed-pred,relative=fixed/pred-1,excess=fixed-risk(T,sum(lt[:5]))))
  R=cov(w,ref[ix(ref,2048,91000+s)]);lr,U=top(R);U=U[:,:5]
  Z=rng.normal(size=(20,d));Z*=.01/np.linalg.norm(Z,axis=1)[:,None]
  targets=np.stack([val(w+z,x) for z in Z])
  for n in [64,128,256,512,1024]:
   inputs=pool[ix(pool,n,92000+s)]
   M=cov(w,inputs);l,H=top(M);H=H[:,:5]
   angle=subspace_angles(U,H)
   op=abs(eigsh(M-R,1,which='LM',return_eigenvectors=False,tol=1e-6,v0=z)[0])
   E=cap(R,U)-cap(R,H)
   assert -1e-7<E<=10*op+1e-7
   recon=Z@H@H.T
   rows['independent'].append(dict(**base,n=n,refgap=lr[4]-lr[5],gap=l[4]-l[5],relgap=1-l[5]/l[4],operator=op,proj=np.sin(angle[0]),fro=np.linalg.norm(np.sin(angle))*np.sqrt(2),excess=E,excess_relative=E/(R.trace()-cap(R,U)),cal_rmse=rms(np.stack([val(w+z,inputs)-val(w+p,inputs) for z,p in zip(Z,recon)])),test_rmse=rms(targets-np.stack([val(w+p,x) for p in recon])),**{f'l{i+1}':v for i,v in enumerate(l)},**{f'angle{i+1}':v for i,v in enumerate(np.degrees(angle))}))
  if s<5:
   xt,yt=[q.numpy().astype(float) for q in data['train']]
   j=ix(xt,128,80100+s);o=val(w,xt[j]);cls=tag=='miniboone'
   g=-.005*jac(w,xt[j]).T@((1/(1+np.exp(-o)) if cls else 2*o)-(1 if cls else 2)*yt[j].ravel())/len(j)
   for i in range(4):
    u=g if i==3 else rng.normal(size=d)
    Q=np.linalg.qr(rng.normal(size=(d,5)))[0]
    for sign in ([1] if i==3 else [-1,1]):
     for r in ([0,.1,.2,.3,.5,1.] if i==3 else [.1,.2,.3,.5,1.]):
      z=g if r==0 else sign*r*np.linalg.norm(w)*u/np.linalg.norm(u)
      info=dict(**base,i=i,sign=sign,scale=r,kind='iso' if i<3 else ('SGD' if r==0 else 'scaledSGD'))
      p=V@(V.T@z)
      rows['paths'].append(dict(**info,**path(w,xp,p,z)))
      tar=val(w+z,x)
      def metric(o):return ((o>0)==y).mean() if cls else rms(o-y)*scale
      m=metric(tar)
      ii=np.argsort(abs(z))[-5:]
      for meth,v in [('Reference',z*0),('Full',z),('Spectral',p),('Random',Q@(Q.T@z)),('Top5',np.where(np.isin(np.arange(d),ii),z,0))]:
       out=val(w+v,x)
       rows['tasks'].append(dict(**info,method=meth,metric=metric(out),gap=metric(out)-m,agreement=((out>0)==(tar>0)).mean() if cls else None,rmse=rms(out-tar)))
       if i==3:rows['anisotropic_prediction'].append(dict(**info,method=meth,cal=(z-v)@C@(z-v),linear=(z-v)@T@(z-v),actual=rms(out-tar)**2))
  save();print(name,s,flush=True)

