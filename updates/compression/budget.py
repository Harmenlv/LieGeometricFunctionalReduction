from projection import *
from measure import pack
@torch.no_grad()
def run(s):
 w,f,c,x,y,X,Y,train,h,n=setup('res',s)
 for mode in ['ind','seq']:
  for i in range(100):
   z=trajectory(s,mode,i);tar=f(w+z,x)
   for k in [10,15]:
    limit=9207*k//5
    v,b=pack(z,h,n,limit-4)
    put(seed=s,mode=mode,i=i+1,k=k,method='Greedy',bytes=len(b)+4,**stats(f(w+v,x),y,tar,v,z))
    ii=z.abs().topk(limit//8).indices
    p=torch.zeros_like(z).scatter_(0,ii,z[ii])
    put(seed=s,mode=mode,i=i+1,k=k,method='Top',bytes=len(ii)*8,**stats(f(w+p,x),y,tar,p,z))
  print(s,mode)
put=stream('budget')
for s in range(5):run(s)
