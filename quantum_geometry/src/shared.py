from main import *
groups=[np.where(np.array([sum(2**j for j,b in enumerate(t) if b) for t in itertools.product(range(4),repeat=4)][1:])==i)[0] for i in range(1,16)]
rows=[]
for s in seeds:
 r=np.random.default_rng(8000+s)
 cal=prep(r,32);test=prep(r,128)
 M=np.hstack([tangent(x) for x in cal])/np.sqrt(32)
 C=M@M.T;block=np.zeros_like(C)
 for j in groups:block[np.ix_(j,j)]=C[np.ix_(j,j)]
 Zc=coord(Z)
 U=Q@rot(r.normal(size=(12,2)));W=Zc@rot(r.normal(size=(3,2)))
 for mode,d in [('full',255),('exchange',12)]:
  z=r.normal(size=(100,d));z*=.25/norm(z,axis=1)[:,None]
  if d==12:z=z@Q.T
  H=unit(ham(z,G))
  for name,F,A in [('State',np.eye(255),C),('Exchange',Q,Q.T@C@Q),('Block',np.eye(255),block),('Fixed',Q,None),('ExRandom',U,None),('LogicRandom',W,None),('Logic',Zc,Zc.T@C@Zc)]:
   if A is not None:l,Y=top(A);F=F@Y[:,:2]
   for k in [1,2]:
    Jk=F[:,:k];p=z@Jk@Jk.T;K=unit(ham(p,G))
    for label,x in [('cal',cal),('test',test)]:
     a=H@x.T;b=K@x.T;f=np.abs((a.conj()*b).sum(1))
     rows.append(dict(seed=s,method=name,k=k,mode=mode,split=label,loss=1-f.mean(),F=f.mean(),sq_loss=1-(f*f).mean(),leak=(abs(b-P@b)**2).sum(1).mean(),gap=l[k-1]-l[k] if A is not None else np.nan,**{f'l{i+1}':l[i] if A is not None else np.nan for i in range(4 if name!='Logic' else 3)}))
save(rows,'shared')
print(pd.DataFrame(rows).query("split=='test'").pivot_table(index=['mode','method'],columns='k',values='loss'))
