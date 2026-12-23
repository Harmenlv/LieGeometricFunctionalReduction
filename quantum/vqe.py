from core import *
import pandas as pd,json
from pathlib import Path
cfg=json.load(open('protocol.json'))
assert len(list(Path('formal').glob('raw*gz')))==20
G,Q=system(2,True)
O=4*G[2]@G[5]+1.2*(G[0]+G[3])+.4*G[2]
def cost(x):return np.vdot(x,O@x).real
rows=[]
for s in cfg['seeds']:
 r=np.random.default_rng(5000+s)
 angles=r.uniform(-np.pi,np.pi,2)
 x=np.diag([1,1,1,-1])@unit(angles[0]*G[1]+angles[1]*G[4])[:,0]
 for i in range(cfg['steps']):
  t=time.perf_counter_ns()
  a=-1j*G@x
  D=a[:,:,None]*x.conj()[None,None,:];D=D+D.conj().transpose(0,2,1)
  C=gram(D.reshape(6,1,-1));build=(time.perf_counter_ns()-t)/1e3
  grad=np.einsum('ijk,kj->i',D,O).real
  if i==0:
   for j in range(6):
    assert abs((cost(unit(G[j]*1e-5)@x)-cost(unit(-G[j]*1e-5)@x))/2e-5-grad[j])<1e-8
  z=-cfg['lr']*grad
  target=unit(ham(z,G))@x
  assert cost(target)<=cost(x)+1e-12
  for name,V,l,timer in candidates(G,Q,C,r,True):
   for k in cfg['k']:
    t=time.perf_counter_ns();U=V[:,:k];p=U@(U.T@z);recon=(time.perf_counter_ns()-t)/1e3
    y=unit(ham(p,G))@x
    F=abs(np.vdot(y,target));tail=norm(ham(z-p,G))
    assert F>=1-tail-1e-10
    rows.append(dict(seed=s,step=i+1,k=k,method=name,F=F,loss=1-F,sq_loss=1-F**2,density=norm(rho(y)-rho(target)),bound=max(0,1-tail),param=norm(z-p),update=norm(z),share=norm(Q.T@z)**2/max(1e-30,norm(z)**2),coverage=energy(C,U)/np.trace(C),energy=cost(target),before=cost(x),reduced=cost(y),energy_error=abs(cost(target)-cost(y)),ground=eigvalsh(O)[0],solve_us=timer,reconstruct_us=recon,build_us=build,gates=5,depth=3))
  x=target
pd.DataFrame(rows).to_csv('formal/circuit.csv.gz',index=False)
