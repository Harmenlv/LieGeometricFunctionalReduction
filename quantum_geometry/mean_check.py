import sys
sys.path.insert(0,'src')
from main import *
rows=[]
for s in seeds:
 cal=prep(np.random.default_rng(8000+s),32)
 A=np.zeros((255,255));C=np.zeros((12,12))
 for x in cal:
  T=tangent(x);A+=T@T.T/32
  R=rho(x);D=(-1j*(B@R-R@B)).reshape(12,-1)
  C+=(D.conj()@D.T).real/32
 H=Q.T@A@Q
 l,U=top(H);w,Vc=top(C)
 p=Q@U[:,:2];q=Q@Vc[:,:2]
 rows.append([s,norm(C-H),norm(p@p.T-q@q.T),l[1]-l[2]])
df=pd.DataFrame(rows,columns='seed operator_error projector_error gap'.split())
print(df.min(),df.max())
assert df.gap.min()>0 and df.iloc[:,1:3].max().max()<1e-11
df.to_csv('results/mean_check.csv',index=False)
# Algebra of the actual alternating circuit
L2=[E[0],E[1]]
for a in L2:
 for b in list(L2):
  z=-1j*(a@b-b@a)
  if np.linalg.matrix_rank(np.stack(L2+[z]).reshape(len(L2)+1,-1),tol=1e-10)>len(L2):L2.append(z)
print('two edges algebra dimension',len(L2))
