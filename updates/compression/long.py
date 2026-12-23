from projection import *
@torch.no_grad()
def run(s):
 w,f,c,x,y,X,Y,train,h,n=setup('res',s)
 B,L,Z=load(s)
 del L,X,Y
 q=f(w,c)
 configs={}
 for k in [10,15]:
  F=factors(B[:k],h,n,1);M=mat(F);S=solver(M@M.T)
  configs[k]=M,S,fit(w,f,c,F),write(F)
 for mode in ['ind','seq']:
  for i in range(100):
   z=trajectory(s,mode,i)
   target=f(w+z,x)
   r=(f(w+z,c)-q).flatten()
   for k,(M,S,H,cost) in configs.items():
    for name,u in [('LR',S((M@z)[None])[0]),('fit',r@H)]:
     p=u@M
     put(seed=s,mode=mode,i=i+1,k=k,method=name,bytes=cost+400*k,**stats(f(w+p,x),y,target,p,z))
  print(s,mode)
put=stream('long')
for s in range(5):run(s)
