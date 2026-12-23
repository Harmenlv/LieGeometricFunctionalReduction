from core import *
import json,pandas as pd,hashlib
from pathlib import Path
cfg=json.load(open('protocol.json'))
out=Path('formal');out.mkdir(exist_ok=False)
(out/'freeze.txt').write_text(str(time.time())+' '+str([hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in ['protocol.json']]))
audit=[];meta=[];phase=[];rows=[]
def op(A):return abs(eigvalsh(A)).max(-1)
def check(n,s,H,G,Q,x,C,D):
 r=np.random.default_rng(s);v=r.normal(size=len(G));v/=norm(v)
 J=ham(Q.T*np.sqrt(n),G)
 U=unit(H);R=rho(x@U.T)
 h=1e-5
 fd=(rho(x@unit(H+h*ham(v,G)).T)-rho(x@unit(H-h*ham(v,G)).T))/(2*h)
 a=dict(n=n,seed=s,herm=norm(G-G.conj().transpose(0,2,1)),bracket=max(norm(J[i]@J[j]-J[j]@J[i]-1j*J[k]) for i,j,k in [(0,1,2),(1,2,0),(2,0,1)]),unitary=norm(U@U.conj().T-np.eye(len(U))),trace=max(abs(np.trace(R,axis1=1,axis2=2)-1)),positive=max(0,-eigvalsh(R).min()),sym=norm(C-C.T),psd=max(0,-eigvalsh(C).min()),fd=norm(fd.flatten()-v@D.reshape(len(G),-1)),phase=norm(D[-1]),normerr=max(abs(norm(x,axis=1)-1)),center=norm(rho(x@unit(H+.7*np.eye(len(H))).T)-R))
 assert max(list(a.values())[2:])<1e-8,a
 audit.append(a)
for n in cfg['n']:
 G,Q=system(n);d=len(G);N=2**n
 for s in cfg['seeds']:
  print(n,s,flush=True)
  r=np.random.default_rng(1000*n+s)
  ref=r.normal(0,cfg['std'],d);H=ham(ref,G)
  x=states(r,N,cfg['cal']);y=states(r,N,cfg['test'])
  t=time.perf_counter();D=deriv(H,G,x);C=gram(D);full=time.perf_counter()-t
  t=time.perf_counter();small=gram(deriv(H,ham(Q.T,G),x));short=time.perf_counter()-t
  assert norm(small-Q.T@C@Q)<1e-10
  check(n,s,H,G,Q,x,C,D)
  E=deriv(H,G,y);T=gram(E)
  np.savez(out/f'{n}_{s}.npz',G=G,Q=Q,C=C,T=T,small=small,ref=ref,x=x,y=y)
  for factor in cfg['phase']:
   g=G[-1]*factor
   phase.append(dict(n=n,seed=s,factor=factor,CH=norm(g)**2,traceless=norm(g-np.trace(g)/N*np.eye(N))**2,state=C[-1,-1]*factor**2,shift=norm(g*.5),F=fid(y@unit(H).T,y@unit(H+.5*g).T).mean(),unique_phase_top=int(factor>1)))
  dirs=samples(r,Q,cfg['m'])
  methods=list(candidates(G,Q,C,r));lam=top(C)[0]
  for mode,A in dirs.items():
   z=(np.array(cfg['scale'])[:,None,None]*A).reshape(-1,d)
   exact=values(H,G,z,y);hn=norm(ham(z,G),axis=(1,2))
   for method,W,l,solve in methods:
    for k in cfg['k']:
     U=W[:,:k];P=U@U.T
     assert norm(P-P.T)+norm(P@P-P)<1e-10 and np.linalg.matrix_rank(P)==k
     t=time.perf_counter_ns();p=(z@U)@U.T;us=(time.perf_counter_ns()-t)/1e3/len(z)
     a=z-p;pred=values(H,G,p,y);F=fid(exact,pred)
     den=norm(rho(exact)-rho(pred),axis=(-1,-2))
     err=np.max(abs(den**2-2*(1-F**2)))
     R=ham(a,G);tail=norm(R,axis=(1,2))
     if method=='Generator':assert max(abs(tail**2-((z@W[:,k:])**2@l[k:])))<1e-10
     L=eigvalsh(R);b=np.maximum(0,1-tail);b2=np.maximum(0,1-(L[:,-1]-L[:,0])**2/8)
     lin=norm(np.einsum('bi,ist->bst',a,E),axis=-1)
     h=op(ham(a[:,:-1],G[:-1]));g=op(ham(p[:,:-1],G[:-1]))
     B=lin+4*(h*(g+h/2))[:,None];b3=np.sqrt(np.maximum(0,1-B**2/2))
     gap=F-b[:,None];worst=np.minimum.reduce([gap,F-b2[:,None],F-b3])
     assert err<1e-10 and worst.min()>=-cfg['tol'],(err,worst.min())
     risk=np.trace((np.eye(d)-P)@C@(np.eye(d)-P))/d
     excess=(lam[:k].sum()-energy(C,U))/d
     assert abs(risk-lam[k:].sum()/d-excess)<1e-10
     if mode=='iso':
      meta.append(dict(n=n,seed=s,method=method,k=k,dim=d,candidate=W.shape[1],gap=l[k-1]-l[k] if k<len(l) else np.nan,phase_weight=P[-1,-1],overlap=norm(Q.T@U)**2/k,coverage=energy(C,U)/np.trace(C),test_coverage=energy(T,U)/np.trace(T),gen_energy=N*k/4,risk=risk,excess=excess,mc=np.mean(((A-A@P)@C*(A-A@P)).sum(1)),full_ms=1000*full,restricted_ms=1000*short,solve_us=solve,reconstruct_us=us,identity_error=err))
     zf=F.mean(1)
     rows.append(pd.DataFrame(dict(n=n,seed=s,method=method,k=k,mode=mode,scale=np.repeat(cfg['scale'],cfg['m']),pair=np.tile(np.arange(cfg['m']),len(cfg['scale'])),Hnorm=hn,param=norm(a,axis=1),tail=tail,F=zf,loss=1-zf,sq_loss=(1-F**2).mean(1),density=den.mean(1),bound=b,slack=gap.mean(1),zero=(b==0).astype(int),center_bound=b2,state_bound=b3.mean(1),linear=lin.mean(1),violations=(worst<-cfg['tol']).sum(1),min_margin=worst.min(1),Fmin=F.min(1),identity_error=err)))
  pd.concat(rows).to_csv(out/f'raw{n}_{s}.csv.gz',index=False);rows=[]
  for name,data in [('meta',meta),('audit',audit),('phase',phase)]:pd.DataFrame(data).to_csv(out/(name+'.csv'),index=False)
print('PASS')
