from projection import *
@torch.no_grad()
def experiment(s):
 w,f,c,x,y,X,Y,train,h,n=setup('res',s)
 B,L,Z=load(s);Z=Z[5:]
 base=f(w,x);tar=[f(w+z,x) for z in Z]
 for k,r in [(5,0),(1,4),(3,2),(5,1),(5,4),(5,16),(10,1),(15,1)]:
  mode="uniform"
  t=sync();torch.cuda.reset_peak_memory_stats();mem=torch.cuda.memory_allocated()
  if r:
   F=factors(B[:k],h,n,r);size=write(F);M=mat(F)
  else:M=B[:k];size=M.nbytes
  G=M@M.T;fn=solver(G)
  build=sync()-t;peak=torch.cuda.max_memory_allocated()-mem
  C=fn(Z@M.T);vz=C@M
  et,_=bench(lambda:fn(Z@M.T));dt,_=bench(lambda:C@M)
  for i,z in enumerate(Z):
   put(seed=s,k=k,r=r,mode=mode,i=i,storage=size,build=build,peak=peak,enc5=et,dec5=dt,**stats(f(w+vz[i],x),y,tar[i],vz[i],z))
  if r:
   t=sync();A=gram(F);solve=solver(A);gramms=1000*(sync()-t)
   U=solve(encode(F,Z));v=decode(F,U)
   ee,m1=bench(lambda:solve(encode(F,Z[:1])))
   de,m2=bench(lambda:decode(F,U[:1]))
   bt,_=bench(lambda:solve(encode(F,Z)))
   sz=sum(len(a.cpu().numpy().tobytes())+(len(b.cpu().numpy().tobytes()) if b is not None else 0) for a,b in F)
   assert sz==size
   eq(seed=s,k=k,r=r,storage=size,gram=(A-G).norm().item(),coef=((C-U).norm()/C.norm()).item(),recon=((v-vz).norm()/vz.norm()).item(),output=max((f(w+p,x)-f(w+q,x)).abs().max().item() for p,q in zip(v,vz)),rmse=np.mean([(f(w+p,x)-t).square().mean().sqrt().item() for p,t in zip(v,tar)]),gramms=gramms,enc=ee,dec=de,batch5=bt,enc_mem=m1,dec_mem=m2,host_peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
   del v
  del M,vz
 print('grid done',s,flush=True)
 for mode,M in [('Spectral',B[:5]),('Random',None)]:
  torch.manual_seed(1000+s)
  if M is None:M=torch.linalg.qr(torch.randn(15,len(w),device='cuda')[:5].T)[0].T
  torch.manual_seed(73000+s)
  for i,g0 in enumerate(Z):
   e=g0/g0.norm();u=torch.randn_like(e);u-=u.dot(e)*e;u/=u.norm()
   for alpha in [0,.25,.5,.75,1]:
    z=g0 if alpha==1 else g0.norm()*(alpha**.5*e+(1-alpha)**.5*u)
    p=(M@z)@M
    anis(seed=s,i=i,method=mode,alpha=alpha,cal=jvp(w,f,c,z-p).square().mean().item(),linear=jvp(w,f,x,z-p).square().mean().item(),actual=(f(w+z,x)-f(w+p,x)).square().mean().item())
 print('mixed done',s,flush=True)
if __name__=='__main__':
 put=stream('grid');eq=stream('equivalence');anis=stream('anisotropic')
 for s in range(5):experiment(s)
