from core import *
import itertools
from scipy.linalg import svdvals
L,_=system(4,True)
J=L.reshape(4,3,16,16).sum(0)
S=sum(j@j for j in J)
l,u=eigh(S)
sectors=[u[:,np.isclose(l,j*(j+1))] for j in range(3)]
V=sectors[0];P=V@V.conj().T
E=np.array([sum(L[i+a]@L[i+3+a] for a in range(3)) for i in [0,3,6]])
def lie(tol):
 b=[]
 def add(a):
  for _ in range(2):
   for v in b:a=a-np.vdot(v,a).real*v
  if norm(a)>tol:b.append(a/norm(a))
 for e in E:add(e)
 for a in b:
  for e in b.copy():add(-1j*(a@e-e@a))
 return np.array(b)
B=lie(1e-9)
G=np.array([reduce(np.kron,t)/4 for t in itertools.product([np.eye(2),*pa],repeat=4)][1:])
D=len(G)
def coord(A):return np.einsum('aij,bij->ab',G.conj(),A).real
Q=coord(B);R=coord(J/norm(J[0]))
flat=G.reshape(D,-1)
def mat(z):return (z@flat).reshape(16,16)
def psi(seed):
 r=np.random.default_rng(abs(seed))
 if seed<0:
  x=np.kron([0,1,-1,0],[0,1,-1,0])/2
  return x if seed==-1 else x.reshape(2,2,2,2).transpose(0,2,1,3).flatten()
 return V@states(r,2,1)[0]
def target(e):return E.sum(0)+2*e*L[2]
def tangent(x):
 a=-1j*np.einsum('ijk,k->ij',G,x)
 a-=np.outer(a@x.conj(),x)
 return np.column_stack((a.real,a.imag))*np.sqrt(2)
def gradient(x,O):
 v=O@x
 return coord(np.array([-1j*(np.outer(x,v.conj())-np.outer(v,x.conj()))]))[:,0]
def cost(x,O):return np.vdot(x,O@x).real
def evolve(x,A):return unit(A)@x
def algebra():
 for tol in [1e-7,1e-9,1e-11,1e-13]:
  b=lie(tol);a=V.conj().T@b@V
  def rank(a):
   f=a.reshape(len(a),-1)
   return (svdvals(np.c_[f.real,f.imag])>tol).sum()
  print(tol,len(b),rank(a),rank(a-np.trace(a,axis1=1,axis2=2)[:,None,None]*np.eye(2)/2))
 print('sector dims',[t.shape[1] for t in sectors])
 print('orth',norm(Q.T@Q-np.eye(len(B))),'spin',max(norm(a@j-j@a) for a in B for j in J))
 print('closure',max(norm(c-mat(Q@(Q.T@coord([c])[:,0]))) for a in B for b in B for c in [-1j*(a@b-b@a)]))
if __name__=='__main__':
 algebra()
 for e in [0,.05,.1,.25,.5]:
  O=target(e);l,v=eigh(O)
  print('exact',e,l[:2],eigvalsh(V.conj().T@O@V)[0],norm(P@v[:,0])**2)
  for s in [-1,-2,71,72,73]:
   x=psi(s);z=gradient(x,O)
   assert norm(z-np.sqrt(2)*tangent(x)@np.r_[(O@x).real,(O@x).imag])<1e-10
   for i in range(100):x=evolve(x,mat(-.45*gradient(x,O)))
   print(s,cost(x,O)-l[0],1-norm(P@x)**2)
