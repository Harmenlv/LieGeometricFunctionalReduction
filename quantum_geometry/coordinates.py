import sys
sys.path.insert(0,'src')
from main import *
algebra()
print('reconstruction',norm(Q.T@flat-B.reshape(12,-1)))
assert all(len(lie(t))==12 for t in [1e-7,1e-9,1e-11,1e-13])
assert norm(Q.T@flat-B.reshape(12,-1))<1e-12
assert norm(flat@flat.conj().T-np.eye(255))<1e-12
records=[]
for s in seeds:
 r=np.random.default_rng(8000+s)
 cal=prep(r,32);test=prep(r,128)
 for split,stateset in [('cal',cal),('test',test)]:
  for idx,x in enumerate(stateset):
   T=tangent(x)
   A=Q.T@(T@T.T)@Q
   D,g=restricted(B,x,O)
   R=np.outer(x,x.conj())
   deriv=(-1j*(B@R-R@B)).reshape(12,-1)
   direct=(deriv.conj()@deriv.T).real
   records.append([s,split,idx,norm(A-D),norm(A-direct),np.linalg.matrix_rank(A,tol=1e-10)])
df=pd.DataFrame(records,columns='seed split idx tangent_error density_error rank'.split())
print(df.iloc[:,3:].max(),df['rank'].min());assert df.iloc[:,3:5].max().max()<1e-12
df.to_csv('results/coordinate.csv',index=False)