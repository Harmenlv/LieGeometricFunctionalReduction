from model import *
import json,csv,hashlib
from pathlib import Path
cfg=json.load(open('protocol.json'))
out=Path('formal');out.mkdir()
(out/'freeze').write_text(str(time.time())+hashlib.sha256(Path('protocol.json').read_bytes()).hexdigest())
sets=np.array([[v>0 for v in t] for t in list(itertools.product(range(4),repeat=4))[1:]])
groups=[np.where((sets==m).all(1))[0] for m in np.unique(sets,axis=0)]
def rot(r,d,k):return np.linalg.qr(r.normal(size=(d,k)))[0]
def project(name,T,k):
 if name=='Full':return None,0
 if name in fixed:return fixed[name][:,:k],0
 if name=='Block':
  cols=[]
  for I in groups:
   l,u=eigh(T[I]@T[I].T)
   for j in range(1,min(len(I),k+1)+1):cols.append((l[-j],I,u[:,-j]))
  cols.sort(key=lambda a:-a[0])
  W=np.zeros((D,k))
  for j,(_,I,v) in enumerate(cols[:k]):W[I,j]=v
  return W,cols[k-1][0]-cols[k][0]
 if name=='State':
  M=T@tie
  l,v=eigh(M.T@M)
  return np.linalg.qr(M@v[:,-k:])[0],l[-k]-l[-k-1]
 A=dict(Exchange=Q,Collective=R,Hard=R,Dictionary=dictionary)[name]
 M=A.T@T
 l,v=eigh(M@M.T)
 return A@v[:,-k:],l[-k]-l[-k-1] if k<len(l) else 0
def measure(x,name,k,t,protocol,z=None):
 start=time.perf_counter_ns()
 T=tangent(x)
 grad=np.sqrt(2)*T@np.r_[(O@x).real,(O@x).imag]
 if z is None:z=-cfg['lr']*grad
 t1=time.perf_counter_ns()
 W,gap=project(name,T,k)
 t2=time.perf_counter_ns()
 p=z if W is None else W@(W.T@z)
 A=mat(p);t3=time.perf_counter_ns()
 y=evolve(x,A);y/=norm(y)
 end=time.perf_counter_ns()
 targetx=evolve(x,mat(z));F=abs(np.vdot(y,targetx))
 residual=mat(z-p);ev=eigvalsh(residual)
 b=max(0,1-norm(residual));center=max(0,1-(ev[-1]-ev[0])**2/8)
 bound=norm(T.T@(z-p))+4*abs(ev).max()*(abs(eigvalsh(A)).max()+abs(ev).max()/2)
 st=np.sqrt(max(0,1-bound**2/2))
 comm=norm(A@P-P@A,2)
 leak=norm(y-P@y)**2
 single=min(1,(norm(x-P@x)+comm)**2)
 assert leak<=single+1e-10 and F>=max(b,center,st)-1e-10 and abs(norm(y)-1)<1e-10
 j=cost(y,S)
 U=spaces[name]
 count=D if W is None else W.shape[1]
 coverage=30 if W is None else norm(W.T@T)**2
 eta=lambda V: norm(V.T@z)**2/norm(z)**2 if norm(z)>1e-10 else np.nan
 total=cost(y,O)
 row=dict(seed=s,eps=e,protocol=protocol,method=name,k=k,step=t,dim=U.shape[1],coeff=count,F=F,F2=F*F,loss=1-F,density=norm(rho(y)-rho(targetx)),original=b,center=center,statebound=st,leak=leak,comm=comm,spincomm=norm(A@S-S@A),localbound=single,J2=j,dJ=j-cost(x,S),variance=norm(S@y)**2-j*j,energy=total,error=total-ground,sector_error=total-sector,groundF=norm(gs.conj().T@y),task_error=abs(total-cost(targetx,O)),eta=eta(Q),retained=eta(W) if W is not None else 1,coverage=coverage/30,risk=(30-coverage)/D,excess=(min(count,30)-coverage)/D,gap=gap,grad_norm=norm(grad),delta=norm(z),directions=D,build_us=(t1-start)/1e3,select_us=(t2-t1)/1e3,encode_us=(t3-t2)/1e3,exp_us=(end-t3)/1e3,dict_bytes=U.nbytes)
 return y,row
I=np.eye(D)
for s in cfg['seeds']:
 r=np.random.default_rng(1234+s)
 tie=rot(r,32,32);dictionary=rot(r,D,12)
 fixed={'Fixed':Q[:,:3],'ExRandom':Q@rot(r,12,3),'ExFull':Q,'Random':rot(r,D,3)}
 spaces={'Full':I,'State':I,'Exchange':Q,'Block':I,'Collective':R,'Hard':R,'Dictionary':dictionary,**fixed}
 for e in cfg['eps']:
  O=target(e);l,u=eigh(O);ground=l[0];gs=u[:,l<ground+1e-9];sector=eigvalsh(V.conj().T@O@V)[0]
  x=psi(s)
  for _ in range(cfg['steps']):x=evolve(x,mat(-cfg['lr']*gradient(x,O)))
  assert cost(x,O)-ground<1e-8
  for k in ([2,1,3] if e==0 and s>0 else [2]):
   names=list(spaces) if k==2 else ['Full','Exchange','Fixed','ExRandom','State','Block']
   traj={a:psi(s) for a in names};cum=dict.fromkeys(names,0.)
   rows=[]
   for t in range(1,101):
    x=traj['Full']
    for a in names:
     for proto in (['A','B'] if k==2 else ['B']):
      y,row=measure(x if proto=='A' else traj[a],a,12 if a=='ExFull' else k,t,proto)
      row['k']=k
      if proto=='B':
       traj[a]=y;cum[a]+=row['comm']
      row['cumulative']=min(1,cum[a]**2) if proto=='B' else row['localbound']
      assert row['leak']<=row['cumulative']+1e-10
      rows.append(row)
   if k==2:assert norm(traj['Hard']-traj['Collective'])<1e-10
   with open(out/f'{s}_{e}_{k}.csv','w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
   print(s,e,k,time.time(),flush=True)
  if e==0:
   rows=[]
   for i in range(30):
    direction=r.normal(size=D);direction/=norm(direction)
    for scale in [.001,.01,.1,.5,1.]:
     for a in spaces:
      _,row=measure(psi(s),a,12 if a=='ExFull' else 2,i,'probe',scale*direction)
      rows.append(row)
   with open(out/f'probe{s}.csv','w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
print('PASS')
