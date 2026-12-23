from train import *
import numpy as np, json, csv, sys
from torch.func import functional_call
torch.backends.cudnn.allow_tf32=False
torch.backends.cuda.matmul.allow_tf32=False
folder='model_bases/'
def sync():
 torch.cuda.synchronize()
 return time.perf_counter()
def setup(kind,s):
 torch.manual_seed(s)
 if kind=='res':
  m=model()
  file=('res12.pt' if not s else (folder if s>=3 else '')+f's{s}_res12.pt')
  m.load_state_dict(torch.load(file,weights_only=True))
  X,Y=data(True)
  cal=X[split()[:64]]
  train=split()[2000:]
  x,y=data(False)
  x,y=x[:256],y[:256]
 else:
  m,_,_,_,X,Y,train=torch.load(kind+'.pt',weights_only=False)
  if kind=='small':nn.utils.vector_to_parameters(torch.load(folder+f'theta_seed_{s}.pt',map_location='cpu',weights_only=True),m.parameters())
  elif s:m.load_state_dict(torch.load(folder+f'{kind}{s}.pt',map_location='cpu',weights_only=True))
  m=m.cuda()
  X,Y=X.cuda(),Y.cuda()
  def take(k,n,offset):
   a=np.load('split.npz')[k]
   return a[torch.randperm(len(a),generator=torch.Generator().manual_seed(offset+s))[:n].numpy()]
  cal=X[take('c',512,40000)]
  ids=take('e',1024,50000)
  x,y=X[ids],Y[ids]
 m.eval()
 shape={n:p.shape for n,p in m.named_parameters()}
 sizes=[z.numel() for z in shape.values()]
 theta=nn.utils.parameters_to_vector(m.parameters()).detach()
 def f(w,x):
  return functional_call(m,{n:v.view(shape[n]) for n,v in zip(shape,w.split(sizes))},(x,))
 return theta,f,cal,x,y,X,Y,train,list(shape.values()),sizes
@torch.no_grad()
def basis(w,f,cal,sizes):
 t=sync()
 torch.cuda.reset_peak_memory_stats()
 d=w.numel()
 res=d>5000000
 N=len(cal)*(10 if res else 1)
 J=torch.empty(N,d,device='cpu' if res else 'cuda')
 i=0
 for x in cal.split(2 if res else 32):
  z=torch.func.jacrev(lambda a:f(a,x).flatten(),chunk_size=10 if res else None)(w)
  J[i:i+len(z)].copy_(z)
  i+=len(z)
  del z
 assert i==N and torch.isfinite(J[0]).all()
 print('jac',sync()-t,N,d)
 G=torch.zeros(N,N,device='cuda')
 candidates=[]
 off=0
 for size in sizes:
  g=torch.zeros_like(G)
  for a in J[:,off:off+size].split(250000,1):
   a=a.contiguous().cuda()
   g.addmm_(a,a.T)
  G+=g
  l,u=torch.linalg.eigh(g.double().cpu())
  for j in range(1,min(15,size)+1):
   candidates.append((l[-j].item(),off,size,u[:,-j]))
  off+=size
 l,u=torch.linalg.eigh(G.double().cpu())
 B=torch.empty(15,d,device='cuda')
 L=torch.zeros_like(B)
 U=u[:,-15:].flip(1).T.float().cuda()
 best=sorted(candidates,key=lambda z:-z[0])[:15]
 off=0
 for size in sizes:
  ids=[j for j,z in enumerate(best) if z[1]==off]
  if ids:V=torch.stack([best[j][3] for j in ids]).float().cuda()
  for a in J[:,off:off+size].split(250000,1):
   a=a.contiguous().cuda()
   sl=slice(off,off+a.shape[1])
   B[:,sl]=U@a
   if ids:L[ids,sl]=V@a
   off+=a.shape[1]
 for M in [B,L]:
  M/=M.norm(dim=1,keepdim=True)
  for i in range(1,15):
   M[i]-=(M[:i]@M[i])@M[:i]
   M[i]/=M[i].norm()
  assert (M@M.T-torch.eye(15,device='cuda')).norm()<.002
 meta=dict(seconds=sync()-t,peak=torch.cuda.max_memory_allocated(),hostJ=J.nbytes if res else 0,eig=(l[-15:].flip(0)/len(cal)).tolist(),blocks=[z[2] for z in best])
 print('basis',meta['seconds'],meta['peak'])
 return B,L,meta
if __name__=='__main__':
 for kind in ['small','large','res']:
  w,f,c,*rest=setup(kind,0)
  basis(w,f,c,rest[-1])
