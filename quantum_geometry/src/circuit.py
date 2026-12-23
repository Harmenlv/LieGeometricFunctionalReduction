from model import *
from direct_lie import *
Z=np.array([V@g@V.conj().T/np.sqrt(2) for g in pa])
def prep(r,n):
 return np.array([evolve(psi(-1),t*E[1]) for t in r.uniform(0,2*np.pi,n)])
def circuit(a):
 x=psi(-1);D=np.zeros((len(a),16),complex)
 for i,t in enumerate(a):
  g=E[(i+1)%2];u=unit(t*g);x=u@x;D=D@u.T;D[i]=-1j*g@x
 return x,D
def optimize(s,k,steps=100,lr=.45):
 a=np.random.default_rng(s).uniform(-np.pi,np.pi,6);O=target(0)
 for i in range(steps+1):
  x,M=circuit(a)
  M-=np.outer(M@x.conj(),x)
  g=2*(M.conj()@(O@x)).real
  W=eigh(2*(M.conj()@M.T).real)[1][:,-k:] if k else np.eye(6)
  v=W@(W.T@g)
  yield i,cost(x,O)-eigvalsh(O)[0],norm(x-P@x)**2,norm(v-g),a.copy()
  a-=lr*v
