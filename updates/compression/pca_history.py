from projection import *
@torch.no_grad()
def run(s):
 w,f,c,x,y,X,Y,train,h,n=setup('res',s)
 B,L,Z=load(s);del L
 assert len(Z)==10
 rng=torch.Generator().manual_seed(94600+s)
 extra=[]
 for steps,bs,lr in [(1,256,.01),(10,128,.005)]:
  for _ in range(5):
   a=w.clone()
   for j in train[torch.randperm(len(train),generator=rng)[:steps*bs]].split(bs):
    with torch.enable_grad():
     loss=nn.functional.cross_entropy(f(a.requires_grad_(),X[j]),Y[j])
     a=(a-lr*torch.autograd.grad(loss,a)[0]).detach()
   extra.append(a-w)
 ZZ=torch.cat([Z,torch.stack(extra)])
 print(s,'hist eigenvalues',torch.linalg.eigvalsh((ZZ@ZZ.T).double().cpu()).tolist())
 del X,Y,extra
 assert torch.linalg.matrix_rank(ZZ@ZZ.T)==20
 configs=[]
 for hist,k in [(10,5),(10,10),(20,5),(20,10),(20,15)]:
  P=principal(ZZ[:hist].contiguous() if hist==20 else Z,k)
  F=factors(P,h,n,1);M=mat(F);S=solver(M@M.T);H=fit(w,f,c,F)
  assert write(F)+400*k==184140*k
  configs.append((hist,k,P,M,S,H))
 bb=f(w,c)
 for mode in ['ind','seq']:
  for i in range(100):
   path='trajectories/'+f'{mode}{s}_{i}.pt'
   z=torch.load(path,map_location='cuda',weights_only=True)
   target=f(w+z,x);r=(f(w+z,c)-bb).flatten()
   for hist,k,P,M,S,H in configs:
    for name,v in [('PCA',(P@z)@P),('LR-PCA',S((M@z)[None])[0]@M),('PCA-fit',(r@H)@M)]:
     put(seed=s,mode=mode,i=i+1,hist=hist,k=k,method=name,bytes=(4*len(w)+400)*k if name=='PCA' else 184140*k,**stats(f(w+v,x),y,target,v,z))
   if i%25==0:print(s,mode,i)
fp=open('compression/pca.csv','w',newline='',buffering=1)
def put(**a):
 if not fp.tell():csv.writer(fp).writerow(a.keys())
 csv.writer(fp).writerow(a.values())
for s in range(5):run(s)
print('DONE')
