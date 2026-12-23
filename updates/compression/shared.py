from projection import *
@torch.no_grad()
def run(s,modes):
 w,f,c,x,y,X,Y,train,h,n=setup('res',s)
 B,L,Z=load(s);P=principal(Z,5)
 F=factors(B[:5],h,n,1);A=factors(P,h,n,1)
 assert write(F)==write(A)==918700
 q=mat(F);pdata=mat(A)
 def dual(M):return solver(M@M.T)(M.T).T
 bb=f(w,c)
 t=sync();R=fit(w,f,c,F);print('fit',s,sync()-t,flush=True)
 R2=fit(w,f,c,A)
 S=solver(gram(F));T=solver(gram(A))
 for mode in modes:
  for i in range(100):
   z=trajectory(s,mode,i);tar=f(w+z,x)
   t=sync();r=(f(w+z,c)-bb).flatten();u=r@R
   v=decode(F,u[None])[0];fitms=(sync()-t)*1e3
   vs={'LR':decode(F,S(encode(F,z[None])))[0],'LR-fit':v,'PCA':(P@z)@P,'LR-PCA':decode(A,T(encode(A,z[None])))[0],'PCA-fit':decode(A,(r@R2)[None])[0],'Dense':(B[:5]@z)@B[:5]}
   for name,p in vs.items():
    put(seed=s,mode=mode,i=i+1,method=name,fitms=fitms,**stats(f(w+p,x),y,tar,p,z))
   if i%25==0:print(s,mode,i,flush=True)
if __name__=='__main__':
 put=stream('shared')
 for s in range(5):run(s,['ind','seq'])
