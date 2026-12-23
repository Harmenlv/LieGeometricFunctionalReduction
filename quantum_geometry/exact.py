import sympy as sp
import numpy as np,sys
sys.path.insert(0,'src')
from model import E,G,Q,B
I=sp.eye(16)
def edge(j):
 M=sp.zeros(16)
 for x in range(16):
  z=list(f'{x:04b}');z[j],z[j+1]=z[j+1],z[j]
  M[int(''.join(z),2),x]=1
 return 2*M-I
def com(x,y):return x*y-y*x
a,b,c=map(edge,range(3))
assert np.array_equal(np.array([a,b,c],float),4*E)
u,v=com(a,b),com(b,c)
L=[a,b,c,u,v,com(b,u),com(c,u),com(c,v),com(c,com(b,u)),com(u,v),com(u,com(c,u)),com(u,com(c,v))]
A=sp.Matrix([list(m) for m in L]);piv={}
for row in A.tolist():
 z=np.array(row,dtype=np.int64)%1009
 for j,w in piv.items():z=(z-z[j]*w)%1009
 j=int(np.flatnonzero(z)[0]);piv[j]=z*pow(int(z[j]),-1,1009)%1009
print('mod 1009 pivots',list(piv))
assert list(piv)==[0,34,17,36,18,66,20,33,65,53,51,83]
R=sp.Matrix([list(com(x,y)) for i,x in enumerate(L) for y in L[:i]])
print('exact ranks',A.rank(),A.col_join(R).rank(), 'brackets',R.rows)
assert A.rank()==A.col_join(R).rank()==12
g=G.reshape(255,-1)
for x in [g.conj()@g.T-np.eye(255),Q.T@Q-np.eye(12),Q.T@g-B.reshape(12,-1)]:
 print('frobenius norm',np.linalg.norm(x));assert np.linalg.norm(x)<1e-12
print('DONE')
S=[a,b,u,com(b,u)]
assert sp.Matrix([list(x) for x in S]).rank()==4
assert sp.Matrix([list(x) for x in S]+[list(com(x,y)) for x in S for y in S]).rank()==4
print('two-edge closure: 4')
