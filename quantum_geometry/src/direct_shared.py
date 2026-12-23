"""Standalone calibration without the ambient Pauli dictionary."""
import numpy as np
from direct_lie import horizontal

def fit(B,states,k):
 C=sum((T:=horizontal(B,x))@T.T for x in states)/len(states)
 l,U=np.linalg.eigh(C)
 return l[::-1],U[:,::-1][:,:k]

if __name__=='__main__':
 from circuit import prep,B
 import pandas as pd
 a=pd.read_csv('results/shared.csv').query("split=='test' and mode=='exchange' and method=='Exchange'")
 rows=[]
 for s in sorted(a.seed.unique()):
  r=np.random.default_rng(8000+s)
  x=prep(r,32)
  y=prep(r,128)
  r.normal(size=(12,2))
  r.normal(size=(3,2))
  r.normal(size=(100,255))
  z=r.normal(size=(100,12))
  z*=.25/np.linalg.norm(z,axis=1)[:,None]
  def output(z):
   l,U=np.linalg.eigh(np.einsum('ij,jkl->ikl',z,B))
   return U@(np.exp(-1j*l)[:,:,None]*(U.conj().transpose(0,2,1)@y.T))
  full=output(z)
  for k in (1,2):
   l,W=fit(B,x,k)
   loss=1-np.abs((full.conj()*output(z@W@W.T)).sum(axis=1)).mean()
   ref=a.query("seed==@s and k==@k").iloc[0]
   rows.append([s,k,loss,abs(loss-ref.loss),max(abs(l[:3]-ref[['l1','l2','l3']].to_numpy(float)))])
 d=pd.DataFrame(rows,columns=['seed','k','loss','loss_diff','spectrum_diff'])
 print(d.max())
 assert d.loss_diff.max()<1e-11 and d.spectrum_diff.max()<1e-11
 d.to_csv('results/direct_shared.csv',index=False)
