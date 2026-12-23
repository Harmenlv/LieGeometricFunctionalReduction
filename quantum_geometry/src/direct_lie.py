import numpy as np
from numpy.linalg import eigh
def horizontal(A,x):
 a=-1j*(A@x)
 a-=np.outer(a@x.conj(),x)
 return np.concatenate((a.real,a.imag),axis=1)*np.sqrt(2)
def restricted(B,x,H):
 T=horizontal(B,x)
 h=H@x
 g=np.sqrt(2)*T@np.concatenate((h.real,h.imag))
 return T@T.T,g
def generate(B,C,g,k=2,lr=.45):
 W=eigh(C)[1][:,-k:]
 v=W@(-lr*(W.T@g))
 return (v@B.reshape(len(B),-1)).reshape(B.shape[1:]),W@W.T
def step(B,x,H):
 C,g=restricted(B,x,H)
 A,P=generate(B,C,g)
 l,u=eigh(A)
 return u@(np.exp(-1j*l)*(u.conj().T@x))
