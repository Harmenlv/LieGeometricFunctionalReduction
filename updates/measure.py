from sweep import *
import shutil,struct
root='trajectories/'
def getbasis(seed,shapes,sizes):
 path=root+f'b{seed}.bin'
 if not os.path.exists(path):
  B=torch.load(f'mixtures/r{seed}.pt',map_location='cpu',weights_only=True)[0][:5].cuda()
  with open(path,'wb') as fp:
   for a,h in zip(B.split(sizes,1),shapes):
    m=a.view(5,h[0],-1)
    if len(h)==1 or sum(m.shape[1:])>=a.shape[1]:parts=[a]
    else:
     q=torch.linalg.eigh((m@m.mT).cpu())[1][:,:,-1:].cuda()
     parts=[q,q.mT@m]
    for p in parts:fp.write(p.cpu().numpy().tobytes())
 assert os.path.getsize(path)==918700
 data=torch.from_numpy(np.fromfile(path,dtype=np.float32)).cuda()
 parts=[]
 for n,h in zip(sizes,shapes):
  m=h[0]
  if len(h)==1 or m+n//m>=n:
   parts.append(data[:5*n].view(5,n))
   data=data[5*n:]
  else:
   j=5*(m+n//m)
   parts.append((data[:5*m].view(5,m,1)@data[5*m:j].view(5,1,-1)).flatten(1))
   data=data[j:]
 assert not len(data)
 M=torch.cat(parts,1)
 return torch.linalg.solve_triangular(torch.linalg.cholesky(M@M.T),M,upper=False)
def pack(z,shapes,sizes,cap):
 pieces=sorted(svdparts(z,shapes,sizes),key=lambda p:-p[0]**2/p[1])
 buf=bytearray()
 v=torch.zeros_like(z)
 offsets=np.cumsum([0]+sizes).tolist()
 for _,cost,off,b,pair in pieces:
  if len(buf)+cost>cap:continue
  if b is None:
   buf.extend(struct.pack('<if',off,z[off].item()))
   v[off]=z[off]
  else:
   a,flip=pair
   c=b@a
   sigma=c.norm()
   unit=c/sigma.clamp_min(1.e-30)
   buf.extend(struct.pack('<if',-1-offsets.index(off),sigma.item()))
   buf.extend(torch.cat([b,unit]).cpu().numpy().tobytes())
   t=torch.outer(b,unit*sigma)
   v[off:off+a.numel()]+=(t.T if flip else t).flatten()
  if len(buf)+8>cap:break
 return v,buf
@torch.no_grad()
def run(seed):
 w,f,c,x,y,X,Y,train,shapes,sizes=setup('res',seed)
 Q=getbasis(seed,shapes,sizes)
 base=f(w,x)
 for mode in ['ind','seq']:
  pref=root+mode+str(seed)
  with open(pref+'.csv','w',newline='') as fp,open(pref+'.coef','wb') as co,open(pref+'.svd','wb') as sv,open(pref+'.top','wb') as top:
   wr=csv.writer(fp).writerow
   wr('seed mode i norm zero spectral svd top full_acc spectral_acc svd_acc top_acc'.split())
   for i in range(100):
    path=pref+'_'+str(i)+'.pt'
    z=torch.load(path,weights_only=True,map_location='cuda')
    target=f(w+z,x)
    coef=Q@z
    co.write(coef.cpu().numpy().tobytes())
    p=f(w+coef@Q,x)
    idx=z.abs().topk(1150).indices
    top.write(idx.int().cpu().numpy().tobytes()+z[idx].cpu().numpy().tobytes())
    t=f(w+torch.zeros_like(z).scatter_(0,idx,z[idx]),x)
    v,buf=pack(z,shapes,sizes,9203)
    sv.write(struct.pack('<I',len(buf))+buf)
    a=f(w+v,x)
    wr([seed,mode,i+1,z.norm().item()]+[(o-target).square().mean().sqrt().item() for o in [base,p,a,t]]+[(o.argmax(1)==y).float().mean().item() for o in [target,p,a,t]])
    fp.flush()

    if i%20==0:print(seed,mode,i,time.time())
  print('done',seed,mode,time.time())
if __name__=='__main__':
 for s in range(5):run(s)
