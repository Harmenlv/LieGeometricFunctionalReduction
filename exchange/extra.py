from model import *
import pandas as pd
algebra()
rows=[]
for e in [0,.05,.1,.25,.5]:
 O=target(e);l,U=eigh(O)
 rows.append([e,l[0],l[1]-l[0],sum(l<l[0]+1e-9),eigvalsh(V.conj().T@O@V)[0],1-norm(P@U[:,0])**2,norm(O@P-P@O)])
pd.DataFrame(rows,columns='eps ground gap multiplicity sector ground_leak comm'.split()).to_csv('exact.csv',index=False)
np.savez('mapping.npz',G=G,Q=Q,B=B,V=V,R=R,J=J,E=E,S=S,Pi0=P,Pi1=sectors[1]@sectors[1].conj().T,Pi2=sectors[2]@sectors[2].conj().T)
rows=[]
Z=coord(np.array([V@g@V.conj().T/np.sqrt(2) for g in pa]))
for s in range(201,211):
 x=psi(s);T=tangent(x)
 for method,U in [('Full',np.eye(D)),('Exchange',Q),('Collective',R),('Sector',Z),('Edges',Q[:,:3])]:
  val=svdvals(U.T@T)**2
  rows.append([s,method,(val>1e-10).sum(),val.sum(),*val[:3]])
 for e in [0,.5]:
  O=target(e);y=x.copy()
  for i in range(100):
   z=gradient(y,O)
   assert norm(Q@(Q.T@z)-Z@(Z.T@z))<1e-9
   assert norm(Z@(Z.T@z)-coord([P@mat(z)@P])[:,0])<1e-9
   y=evolve(y,mat(-.45*Z@(Z.T@z)))
  assert abs(cost(y,O)-eigvalsh(V.conj().T@O@V)[0])<1e-8
pd.DataFrame(rows,columns='seed method rank trace l1 l2 l3'.split()).to_csv('spectrum.csv',index=False)
r=np.random.default_rng(311);z=r.normal(size=D);z/=norm(z)
x=psi(201)
assert abs((cost(evolve(x,mat(z)*1e-5),O)-cost(evolve(x,-mat(z)*1e-5),O))/2e-5-gradient(x,O)@z)<1e-8
print('sector-only control passed')
for j,M in enumerate(sectors):
 x=M@states(r,M.shape[1],1)[0]
 for A in [B[3],J[0],mat(z)]:
  y=evolve(x,A)
  print(j,norm(y-M@(M.conj().T@y))**2)
print('broken background',norm((np.eye(16)-P)@evolve(psi(201),B[3]+L[2]))**2)
