from circuit import *
import pandas as pd,json
from time import perf_counter_ns as tick
cfg=json.load(open('protocol.json'));seeds=cfg['seeds']
O=target(0);base=eigvalsh(O)[0]
def save(rows,n):pd.DataFrame(rows).to_csv('results/'+n+'.csv',index=False)
def rawgrad(x,H):
 v=H@x
 return -1j*(np.outer(x,v.conj())-np.outer(v,x.conj()))
def ambient_restriction(x,H):
 T=tangent(x);h=H@x
 g=np.sqrt(2)*T@np.r_[h.real,h.imag]
 M=Q.T@T
 return M@M.T,Q.T@g
def eq():
 rows=[]
 for s in seeds:
  for e in cfg['fields']:
   H=target(e);x=y=psi(s)
   for i in range(100):
    C,g=ambient_restriction(x,H);D,d=restricted(B,x,H)
    A,U=generate(B,C,g);a,u=generate(B,D,d)
    b=mat(Q@(-.45*(U@g)))
    x=evolve(x,b);y=step(B,y,H)
    rows.append(dict(seed=s,eps=e,step=i+1,C=norm(C-D),gradient=norm(g-d),projector=norm(U-u),generator=norm(b-a),rho=norm(rho(x)-rho(y)),energy=abs(cost(x,H)-cost(y,H)),loss=1-abs(np.vdot(x,y))))
 save(rows,'equivalence');print(pd.DataFrame(rows).max())
def basis0(x):
 return eigh(restricted(B,x,O)[0])[1][:,-2:]
def method(x,m,r,W):
 t=tick()
 H=O;A=None;D=B;T=None
 if m in ['Full','Task','Logic','ExFull','Static','Logic2','Refresh','LogicRefresh']:
  if m in ['Full','Task']:A=rawgrad(x,H)
  else:
   if m in ['Logic','Logic2','LogicRefresh']:D=Z
   if m=='Logic2':D=Z[:2]
   if m=='Static':D=W
   g=2*((-1j*(D@x)).conj()@(H@x)).real
 else:
  T=horizontal(B if m=='Direct' else G,x)
  h=H@x;g=np.sqrt(2)*T@np.concatenate((h.real,h.imag))
 t1=tick()
 if m=='Ambient':T=Q.T@T;g=Q.T@g
 if m in ['Direct','Ambient']:C=T@T.T
 if m=='State':C=T.T@T
 t2=tick();U=None
 if m in ['Direct','Ambient']:U=eigh(C)[1][:,-2:]
 if m=='State':D=G;U=rot(T@eigh(C)[1][:,-2:])
 if m in ['Haar','Anchor']:D=G;U=rot(T@(r.normal(size=(32,2)) if m=='Haar' else W))
 if m=='Task':
  g=coord([A])[:,0];D=G;A=None
  U=(g/norm(g))[:,None] if norm(g)>1e-14 else rot(horizontal(G,x)@W[:,:1])
 if m in ['Refresh','LogicRefresh']:U=rot(r.normal(size=(len(D),2)))
 t3=tick()
 if U is not None:g=U@(U.T@g)
 t4=tick()
 if A is None:A=(g@D.reshape(len(D),-1)).reshape(16,16)
 A=-.45*A
 t5=tick()
 y=evolve(x,A);y/=norm(y)
 return y,np.diff([t,t1,t2,t3,t4,t5,tick()])/1000
def rot(a):return np.linalg.qr(a)[0]
def run(m,s):
 r=np.random.default_rng(s+6000);x=psi(s);init=tick()
 W=(basis0(x).T@B.reshape(12,-1)).reshape(2,16,16) if m=='Static' else r.normal(size=(32,2)) if m in ['Anchor','Task'] else None
 setup=(tick()-init)/1000
 times=[];trace=[]
 for i in range(100):
  x,dt=method(x,m,r,W);times.append(dt)
  trace.append((cost(x,O)-base,norm(x-P@x)**2))
 a=np.array(trace);hits=np.where(a[:,0]<=1e-6)[0]
 return dict(seed=s,method=m,error=a[-1,0],peak=a[:,1].max(),success=int(a[-1,0]<=1e-6),first=hits[0]+1 if len(hits) else np.nan,setup=setup,**dict(zip(['gradient_with_D','gram','eig','encode','reconstruct','evolve'],np.sum(times,0))),total=np.sum(times)+setup)
def timing():
 methods=['Full','State','Ambient','Direct','ExFull','Static','Logic']
 for m in methods:run(m,80)
 rows=[];r=np.random.default_rng(820)
 for i in range(7):
  t=tick();lie(1e-9);elapsed=(tick()-t)/1000
  for m in r.permutation(methods):rows.append(dict(run(m,401+i),rep=i,closure=elapsed))
 save(rows,'timing_raw')
 a=pd.DataFrame(rows);print(a.groupby('method').total.median())
 a.groupby('method')[['setup','gradient_with_D','gram','eig','encode','reconstruct','evolve','total']].quantile([.25,.5,.75]).to_csv('results/timing_summary.csv')
def fair():
 rows=[];diag=[]
 for s in seeds:
  for m in ['Full','State','Haar','Anchor','Task','Direct','Static','Logic','Logic2','Refresh','LogicRefresh','ExFull']:rows.append(run(m,s))
  x=psi(s)
  for i in range(100):
   T=tangent(x);g=gradient(x,O);v=eigvalsh(T.T@T)
   y,_=method(x,'Task',None,np.ones((32,2)))
   diag.append([s,i,norm(T@(T.T@g)-g),norm(y-evolve(x,-.45*rawgrad(x,O))),v[-1],v[-30],v[-31]])
   x=y
 save(rows,'fair_baselines')
 pd.DataFrame(diag,columns='seed step outside difference max min_positive null'.split()).to_csv('results/degeneracy_analysis.csv',index=False)
 print(pd.DataFrame(rows).groupby('method')[['error','success','first','peak']].mean())
def vqe():
 rows=[]
 for s in seeds:
  for k in [0,1,2]:
   for i,e,l,d,a in optimize(s,k):rows.append(dict(seed=s,k=k,step=i,error=e,leak=l,gradient_loss=d,**{f"angle{j}":v for j,v in enumerate(a)}))
 save(rows,'circuit')
if __name__=='__main__':timing();eq();fair();vqe()
