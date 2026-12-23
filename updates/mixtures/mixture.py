from sweep import *
import math
@torch.no_grad()
def runmix(kind,s):
 print(kind,s,time.time())
 dest=f'mixtures/{kind}{s}'
 w,f,c,x,y,X,Y,train,shapes,sizes=setup(kind,s)
 d=len(w)
 if kind=='res':
  while not os.path.exists(f'mixtures/r{s}.pt'):time.sleep(2)
  B,L=torch.load(f'mixtures/r{s}.pt',weights_only=True)
 else:B,L,_=basis(w,f,c,sizes)
 meta=json.load(open(f'model_bases/{kind}{s}.json'))
 torch.manual_seed(1000+s)
 R=torch.randn(15,d,device='cuda')
 for j in range(15):
  if j:R[j]-=(R[:j]@R[j])@R[:j]
  R[j]/=R[j].norm()
 base=f(w,x)
 updates=torch.load(f'model_bases/{kind}{s}_updates.pt',weights_only=True)[5:].cuda()
 budget=4*5*(d/100+1)
 torch.manual_seed(73000+s)
 with open(dest+'.csv','w',newline='') as file:
  write=csv.writer(file).writerow
  write('model seed pair alpha norm method k bytes param_error function_rmse zero_rmse svd5_energy'.split())
  for i,g in enumerate(updates):
   norm=g.norm()
   h=g/norm
   u=torch.randn_like(g)
   u-=torch.dot(u,h)*h
   u/=u.norm()
   assert abs(torch.dot(u,h).item())<1e-5
   for alpha in [0,.1,.25,.5,.75,.9,1]:
    z=math.sqrt(1-alpha)*u+math.sqrt(alpha)*h
    z=z*(norm/z.norm()) if alpha!=1 else g
    target=f(w+z,x)
    def error(a):return (a-target).square().mean().sqrt().item()
    zero=error(base)
    parts=svdparts(z,shapes,sizes)
    costs=np.cumsum([p[1] for p in parts])
    n=int(np.searchsorted(costs,budget,side='right'))
    def svd(k):
     v=torch.zeros_like(z)
     for _,_,off,b,pair in parts[:k]:
      if b is None:v[off]=z[off]
      else:
       a,flip=pair
       t=torch.outer(b,b@a)
       v[off:off+a.numel()]+=(t.T if flip else t).flatten()
     return v
    v=svd(5)
    energy=(v.norm()/norm).square().item()
    def score(method,k,cost,v):
     write([kind,s,i,alpha,norm.item(),method,k,cost,((v-z).norm()/norm).item(),error(f(w+v,x)),zero,energy])
    score('SVD',5,int(costs[4]),v)
    score('SVD-budget',n,int(costs[n-1]) if n else 0,svd(n))
    for label,M in [('Spectral',B),('Lie-Structured',L),('Random',R)]:
     k=5
     cost=4*(k+(sum(meta['blocks'][:k])+k if M is L else d*k)/100)
     score(label,k,cost,(M[:k]@z)@M[:k])
    count=int(budget//8)
    idx=z.abs().topk(count).indices
    for label,k in [('Top',5),('Top-budget',count)]:
     score(label,k,8*k,torch.zeros_like(z).scatter_(0,idx[:k],z[idx[:k]]))
   file.flush()
   print('pair',i,time.time())
if __name__=='__main__':
 for kind in ['small','medium','large','res']:
  for s in range(5 if kind=='res' else 10):runmix(kind,s)
 print('FINISHED')
