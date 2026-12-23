from basis import *
K=[1,3,5,8,10,15]
def updates(w,f,X,Y,train,res,s):
 torch.manual_seed(60000+s)
 for i in range(10):
  z=torch.randn_like(w)
  z=z/z.norm()
  yield 'iso',i,z*.01
  yield 'rel1',i,z*(.01*w.norm())
  yield 'rel10',i,z*(.1*w.norm())
 for mode,steps,bs,lr in [('sgd',1,256,.01),('multi',10,128,.005)]:
  for i in range(5):
   v=w.clone()
   ids=train[torch.randperm(len(train))[:steps*bs]]
   for j in ids.split(bs):
    with torch.enable_grad():
     p=f(v.requires_grad_(),X[j])
     loss=nn.functional.cross_entropy(p,Y[j]) if res else nn.functional.binary_cross_entropy_with_logits(p.flatten(),Y[j].float().flatten())
     v=(v-lr*torch.autograd.grad(loss,v)[0]).detach()
   yield mode,i,v-w
def svdparts(delta,shapes,sizes):
 result=[]
 off=0
 for z,h in zip(delta.split(sizes),shapes):
  if len(h)==1:
   for j,val in enumerate(z.abs().tolist()):
    result.append((val,8,off+j,None,None))
  else:
   a=z.view(h[0],-1)
   flip=a.shape[0]>a.shape[1]
   if flip:a=a.T
   l,u=torch.linalg.eigh(a@a.T)
   for j,val in enumerate(l.flip(0).clamp_min(0).sqrt().tolist()):
    result.append((val,4*(sum(a.shape)+2),off,u[:,-1-j],(a,flip)))
  off+=len(z)
 return sorted(result,key=lambda z:-z[0])
@torch.no_grad()
def run(kind,s):
 prefix=folder+kind+str(s)
 if os.path.exists(prefix+'.json'):return
 print(kind,s)
 res=kind=='res'
 w,f,c,x,y,X,Y,train,shapes,sizes=setup(kind,s)
 B,L,meta=basis(w,f,c,sizes)
 torch.manual_seed(1000+s)
 d=len(w)
 R=torch.randn(15,d,device='cuda')
 for j in range(15):
  if j:R[j]-=(R[:j]@R[j])@R[:j]
  R[j]/=R[j].norm()
 assert (R@R.T-torch.eye(15,device='cuda')).norm()<.002
 base=f(w,x)
 def acc(p):return ((p.argmax(1) if res else p.flatten()>0)==y.flatten()).float().mean().item()
 meta.update(d=d,acc=acc(base),cal=len(c),test=len(x))
 budget=4*5*(d/100+1)
 def rmse(p):return (p-target).square().mean().sqrt().item()
 saved=[]
 with open(prefix+'.csv','w',newline='') as file:
  write=csv.writer(file).writerow
  write('model seed mode i norm method k bytes rmse acc ms'.split())
  for mode,i,z in updates(w,f,X,Y,train,res,s):
   if not i:print(mode,sync())
   if mode in ('sgd','multi'):saved.append(z.cpu())
   target=f(w+z,x)
   key=[kind,s,mode,i,z.norm().item()]
   write(key+['Full Update',d,4*d,0,acc(target),''])
   write(key+['Zero',0,0,rmse(base),acc(base),''])
   def score(name,k,cost,func):
    start=sync()
    v=func()
    ms=(sync()-start)*1000
    p=f(w+v,x)
    write(key+[name,k,cost,rmse(p),acc(p),ms])
   for name,M in [('Spectral',B),('Lie-Structured',L),('Random Subspace',R)]:
    for k in K:
     cost=4*(k+(sum(meta['blocks'][:k])+k if M is L else d*k)/100)
     score(name,k,cost,lambda:(M[:k]@z)@M[:k])
   count=int(budget//8)
   idx=z.abs().topk(max(count,15)).indices
   for k in sorted(set(K+[count])):
    score('Top-k Magnitude',k,8*k,lambda:torch.zeros_like(z).scatter_(0,idx[:k],z[idx[:k]]))
   parts=svdparts(z,shapes,sizes)
   costs=np.cumsum([p[1] for p in parts])
   n=int(np.searchsorted(costs,budget,side='right'))
   def reconstruct():
    v=torch.zeros_like(z)
    for _,_,off,u,pair in parts[:k]:
     if u is None:v[off]=z[off]
     else:
      a,flip=pair
      b=torch.outer(u,u@a)
      v[off:off+a.numel()]+=(b.T if flip else b).flatten()
    return v
   for k in sorted(set(K+[n])):
    score('Layerwise SVD',k,int(costs[k-1]) if k else 0,reconstruct)
   file.flush()
 torch.save(torch.stack(saved),prefix+'_updates.pt')
 json.dump(meta,open(prefix+'.json','w'))
 print('done',kind,s,meta['acc'])
if __name__=='__main__':
 for kind in sys.argv[1:]:
  for s in range(5 if kind=='res' else 10):run(kind,s)
