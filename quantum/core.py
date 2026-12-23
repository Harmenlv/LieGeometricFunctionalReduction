import numpy as np,time
from scipy.linalg import expm,expm_frechet
from functools import reduce
from numpy.linalg import norm,eigvalsh,eigh
pa=np.array([[[0,1],[1,0]],[[0,-1j],[1j,0]],[[1,0],[0,-1]]],complex)
def system(n,circuit=False):
 L=np.array([reduce(np.kron,[P if j==i else np.eye(2) for j in range(n)]) for i in range(n) for P in pa])
 G=list(L/2)
 if not circuit:G+=[L[3*i+2]@L[3*i+5]/2 for i in range(n-1)]+[np.eye(2**n)/2]
 B=np.zeros((len(G),3));B[:3*n]=np.tile(np.eye(3),(n,1))
 return np.array(G),B/np.sqrt(n)
def states(r,N,count):
 x=r.normal(size=(count,N))+1j*r.normal(size=(count,N))
 return x/norm(x,axis=1)[:,None]
def ham(z,G):return np.einsum('...i,ijk->...jk',z,G)
def unit(H):
 l,u=eigh(H)
 return (u*np.exp(-1j*l)[...,None,:])@u.conj().swapaxes(-1,-2)
def rho(x):return x[...,None]*x.conj()[...,None,:]
def deriv(H,G,x):
 v=x@expm(-1j*H).T
 a=np.array([x@expm_frechet(-1j*H,-1j*g,compute_expm=False).T for g in G])
 t=a[...,None]*v.conj()[:,None,:]
 return (t+t.conj().swapaxes(-1,-2)).reshape(len(G),len(x),-1)
def gram(D):
 a=D.reshape(len(D),-1)
 return (a.conj()@a.T).real/D.shape[1]
def top(C):
 l,V=eigh(C)
 return l[::-1],V[:,::-1]
def candidates(G,Q,C,r,circuit=False):
 d=len(G);I=np.eye(d);H=G.reshape(d,-1);A=(H.conj()@H.T).real
 T=A.copy()
 if not circuit:T[-1,-1]=0
 groups=np.minimum(np.arange(d)//3,len(G)//3+1)
 if not circuit:groups[3*int(round(np.count_nonzero(Q)/3)):]=99
 block=C*(groups[:,None]==groups)
 R=np.linalg.qr(r.normal(size=(d,d)))[0]
 lookup={'Generator':(I,A),'Traceless':(I,T),'State':(I,C),'Lie':(Q,Q.T@C@Q),'Block':(I,block),'Random':(R,np.zeros_like(A)),'Dictionary':(R[:,:3],R[:,:3].T@C@R[:,:3])}
 for name,(U,M) in lookup.items():
  t=time.perf_counter_ns()
  l,V=top(M)
  W=U if name=='Random' else U@V
  yield name,W,l,(time.perf_counter_ns()-t)/1e3
def values(H,G,z,x):
 return np.einsum('bij,sj->bsi',unit(H+ham(z,G)),x)
def fid(a,b):return np.abs((a.conj()*b).sum(-1))
def energy(C,U):return np.trace(U.T@C@U)
def samples(r,Q,m):
 d=len(Q)
 def u(n):
  a=r.normal(size=(m,n));return a/norm(a,axis=1)[:,None]
 a=u(3)@Q.T;b=u(d);b-=b@Q@Q.T;b/=norm(b,axis=1)[:,None]
 return {'iso':u(d),'shared':a,'mixed':(a+b)/np.sqrt(2),'outside':b}
