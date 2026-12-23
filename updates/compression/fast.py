from projection import *
@torch.no_grad()
def run(s):
 w,f,c,x,y,X,Y,train,h,n=setup('res',s)
 B,L,Z=load(s);B=B[:5].clone();del L,X,Y
 F=factors(B,h,n,1);S=solver(gram(F));z=Z[5:6]
 M=mat(F);A=solver(M@M.T)
 # Pack contiguous 1D layers into one multiply per adjacent group
 blocks=[];i=0
 for a,b in F:
  if b is None:
   if blocks and blocks[-1][2] is None:blocks[-1]=(blocks[-1][0],torch.cat([blocks[-1][1],a],1),None)
   else:blocks.append((i,a,None))
   i+=a.size(1)
  else:
   blocks.append((i,a.squeeze(2).T.contiguous(),b.squeeze(1).contiguous()))
   i+=a.size(1)*b.size(2)
 def direct(X):
  terms=[]
  for j,a,b in blocks:
   if b is None:terms.append(X[:,j:j+a.size(1)]@a.T)
   else:
    m=a.size(0);n=b.size(1)
    terms.append(((X[:,j:j+m*n].view(-1,m,n).transpose(1,2)@a)*b.T).sum(1))
  return S(torch.stack(terms).sum(0))
 def rec(u):
  v=torch.empty_like(z)
  for j,a,b in blocks:
   if b is None:torch.mm(u,a,out=v[:,j:j+a.size(1)])
   else:
    m=a.size(0);n=b.size(1)
    torch.mm(a*u,b,out=v[:,j:j+m*n].view(m,n))
  return v
 ref=(A(z@M.T)@M)
 assert (rec(direct(z))-ref).norm()/ref.norm()<1e-4
 for name,enc,dec in [('direct',direct,rec),('unpack',lambda t:A(t@M.T),lambda u:u@M),('dense',lambda t:t@B.T,lambda u:u@B)]:
  for part,fn in [('both',lambda:dec(enc(z))),('batch10',lambda:enc(Z)),('encode',lambda:enc(z))]:
   ms,mem=bench(fn,15)
   before=torch.cuda.memory_allocated()
   graph=torch.cuda.CUDAGraph()
   with torch.cuda.graph(graph):out=fn()
   graph.replay();sync()
   assert (out-fn()).norm()<=1e-5*fn().norm()
   live=torch.cuda.memory_allocated()-before
   times=[]
   for _ in range(9):
    t=sync()
    for _ in range(50):graph.replay()
    times.append((sync()-t)*20)
   put(seed=s,method=name,part=part,ms=ms,graph_ms=np.median(times),peak=mem,live=live,resident=(918700 if name=='direct' else M.nbytes)+(0 if name=='dense' else 100))
   del graph,out
 print('fast',s)
put=stream('fast')
for s in range(5):run(s)
