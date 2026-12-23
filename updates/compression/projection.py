from basis import *
import resource
def factors(B,shapes,sizes,r):
 k=len(B);parts=[]
 for v,h in zip(B.split(sizes,1),shapes):
  m=h[0];n=v.shape[1]//m
  if len(h)==1 or (m+n)*r>=m*n:parts.append((v.clone(),None));continue
  X=v.view(k,m,n)
  q=torch.linalg.eigh((X@X.mT).cpu())[1][:,:,-r:].flip(2).contiguous().cuda()
  parts.append((q,(q.mT@X).contiguous()))
 return parts
def write(F):
 return sum(a.numel()+(0 if b is None else b.numel()) for a,b in F)*4
def gram(F):
 G=0
 for a,b in F:
  if b is None:G=G+a@a.T
  else:G=G+((a.mT[:,None]@a[None])*(b[:,None]@b.mT[None])).sum((2,3))
 return G
def mat(F):return torch.cat([a if b is None else (a@b).flatten(1) for a,b in F],1)
def encode(F,Z):
 i=0;U=0
 for a,b in F:
  d=a.shape[1] if b is None else a.shape[1]*b.shape[2]
  x=Z[:,i:i+d];i+=d
  if b is None:U=U+x@a.T
  else:
   h=x.view(len(Z),a.shape[1],-1)
   if h.shape[1]<h.shape[2]:U=U+((h[:,None]@b.mT[None])*a[None]).sum((2,3))
   else:U=U+((a.mT[None]@h[:,None])*b[None]).sum((2,3))
 return U
def decode(F,U):
 out=[]
 for a,b in F:
  if b is None:out.append(U@a)
  else:
   left=(a.permute(1,0,2).reshape(a.shape[1],-1))
   out.append((left@(U[:,:,None,None]*b).flatten(1,2)).flatten(1))
 return torch.cat(out,1)
def solver(G):
 l,V=torch.linalg.eigh(G.double())
 ix=l>l[-1]*1e-6
 if ix.all():
  L=torch.linalg.cholesky(G)
  return lambda x:torch.cholesky_solve(x.T,L).T
 H=(V[:,ix]/l[ix])@V[:,ix].T
 return lambda x:x@H.float()
def jvp(w,f,c,v):return torch.func.jvp(lambda a:f(a,c),(w,),(v,))[1].flatten()
def fit(w,f,c,F):
 eye=torch.eye(len(F[0][0]),device='cuda')
 H=torch.stack([jvp(w,f,c,decode(F,u[None])[0]) for u in eye])
 return torch.linalg.pinv(H.double().cpu(),rtol=1e-5).float().cuda()
def principal(Z,k):
 l,U=torch.linalg.eigh((Z@Z.T).cpu().double())
 return (U[:,-k:].flip(1)/l[-k:].flip(0).sqrt()).T.float().cuda()@Z
def load(s):
 B,L=torch.load(f'mixtures/r{s}.pt',map_location='cuda',weights_only=True)
 Z=torch.load(f'model_bases/res{s}_updates.pt',weights_only=True,map_location='cuda')
 return B,L,Z
def trajectory(s,mode,i):
 p=f'{mode}{s}_{i}.pt'
 return torch.load('trajectories/'+p,map_location='cuda',weights_only=True)
def stream(name):
 fp=open('compression/'+name+'.csv','w',newline='',buffering=1)
 def put(**a):
  if not fp.tell():csv.writer(fp).writerow(a.keys())
  csv.writer(fp).writerow(a.values())
 return put
def stats(o,y,t,v,z):
 return dict(rmse=(o-t).square().mean().sqrt().item(),acc=(o.argmax(1)==y).float().mean().item(),agree=(o.argmax(1)==t.argmax(1)).float().mean().item(),ce=nn.functional.cross_entropy(o,y).item(),param=((v-z).norm()/z.norm()).item())
def bench(fn,n=7):
 fn();sync();torch.cuda.reset_peak_memory_stats();m=torch.cuda.memory_allocated()
 times=[]
 for _ in range(n):
  t=sync();fn();times.append((sync()-t)*1000)
 return np.median(times),torch.cuda.max_memory_allocated()-m
def krylov(w,f,c,k,s,n=32):
 torch.manual_seed(10000+s)
 q=torch.randn_like(w);q/=q.norm()
 Q=torch.empty(n,len(w),device='cuda');H=torch.zeros(n,n,device='cuda')
 for i in range(n):
  Q[i]=q
  v=jvp(w,f,c,q)
  z=torch.func.vjp(lambda a:f(a,c).flatten(),w)[1](v)[0]/len(c)
  for _ in range(2):
   h=Q[:i+1]@z;z-=h@Q[:i+1];H[:i+1,i]+=h
  b=z.norm();q=z/b
  if i+1<n:H[i+1,i]=b
 l,U=torch.linalg.eigh(((H+H.T)/2).cpu().double())
 return U[:,-k:].flip(1).T.float().cuda()@Q,float((b.cpu()*U[-1,-k:].abs()/l[-k:]).max())
