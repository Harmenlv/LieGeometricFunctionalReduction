from projection import *
import gc,platform
torch.set_num_threads(5)
print(torch.__version__,torch.cuda.get_device_name(),platform.platform())
@torch.no_grad()
def timed(w,f,c,seed,kind,start):
 gc.collect();torch.cuda.empty_cache();sync()
 torch.cuda.reset_peak_memory_stats();base=torch.cuda.memory_allocated()
 record=dict(seed=seed,method=kind,start=start)
 timers={};t0=last=sync()
 def mark(key):
  nonlocal last
  now=sync();timers[key]=timers.get(key,0)+now-last;last=now
 if kind=='dual':
  N=640;d=w.numel();J=torch.empty(N,d,device='cpu')
  pull=torch.func.vjp(lambda a:f(a,c).flatten(),w)[1]
  eye=torch.eye(N,device='cuda')
  for i,x in enumerate(eye.split(10)):
   z=torch.vmap(pull)(x)[0]
   J[i*10:i*10+10].copy_(z);del z
  del pull,eye
  mark('jac_cpu')
  G=torch.zeros(N,N,device='cuda')
  for chunk in J.split(250000,1):
   a=chunk.contiguous().cuda();G.addmm_(a,a.T);del a
  mark('gram')
  l,u=torch.linalg.eigh(G.double().cpu())
  U=u[:,-5:].flip(1).T.float().cuda()
  mark('eig')
  V=torch.empty(5,d,device='cuda')
  for i,chunk in enumerate(J.split(250000,1)):
   a=chunk.contiguous().cuda()
   V[:,i*250000:i*250000+a.shape[1]]=U@a;del a
  V/=V.norm(dim=1,keepdim=True)
  mark('recover')
 else:
  torch.manual_seed(10000+2*seed+start)
  q=torch.randn_like(w);q/=q.norm()
  Q=torch.empty(24,len(w),device='cuda');H=torch.zeros(24,24,device='cuda')
  mark('init')
  for i in range(24):
   Q[i]=q;v=jvp(w,f,c,q);mark('jvp')
   z=torch.func.vjp(lambda a:f(a,c).flatten(),w)[1](v)[0]/len(c)
   mark('vjp')
   for _ in range(2):
    h=Q[:i+1]@z;z-=h@Q[:i+1];H[:i+1,i]+=h
   b=z.norm();q=z/b
   if i+1<24:H[i+1,i]=b
   mark('orth')
  l,U=torch.linalg.eigh(((H+H.T)/2).cpu().double());mark('eig')
  V=U[:,-5:].flip(1).T.float().cuda()@Q;mark('recover')
 record.update(timers,total=last-t0,peak=torch.cuda.max_memory_allocated(),increment=torch.cuda.max_memory_allocated()-base,base=base)
 print(record)
 return V,record
@torch.no_grad()
def run(s):
 w,f,c,x,y,X,Y,train,h,n=setup('res',s);del X,Y,x,y,train
 assert w.numel()==11173962 and f(w,c).shape==(64,10)
 # Warm both derivative kernels before timing. Return CPU copies outside the timer.
 torch.func.jacrev(lambda a:f(a,c[:2]).flatten(),chunk_size=10)(w)
 krylov(w,f,c,5,2*s,3)
 ref=torch.randn(640,640,device='cuda');torch.linalg.eigh((ref@ref.T).cpu().double());del ref
 jobs=[('dual',0),('mf',0),('mf',1)]
 if s%2:jobs=jobs[::-1]
 results={}
 for kind,start in jobs:
  V,row=timed(w,f,c,s,kind,start)
  results[kind,start]=(V.cpu(),row);del V
 D=results['dual',0][0].cuda()
 for A,row in results.values():
  V=A.cuda();row['overlap']=float((V@D.T).square().sum()/5)
  err=[]
  for v in V:
   a=torch.func.vjp(lambda p:f(p,c).flatten(),w)[1](jvp(w,f,c,v))[0]/len(c)
   err.append(float((a-a.dot(v)*v).norm()/a.norm()))
  row['residual']=max(err)
  with open('compression/cost.jsonl','a') as out:out.write(json.dumps(row)+'\n')
  print('validation',row['overlap'],row['residual'])
open('compression/cost.jsonl','w').close()
for s in range(5):run(s)
print('DONE')

