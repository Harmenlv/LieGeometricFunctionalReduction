from main import *
from pathlib import Path
from scipy.stats import t
rows=[]
for s in seeds:
 x=prep(np.random.default_rng(8000+s),32)
 C=sum(tangent(v)@tangent(v).T for v in x)/len(x)
 A=Q.T@C@Q;Zc=coord(Z)
 rhos=np.mean(rho(x),axis=0);ev=eigvalsh(rhos)[-1]
 l,Y=top(A);w,U=top(C)
 ideal=Zc.T@C@Zc
 bloch=np.sqrt(2)*np.einsum('aij,sji->sa',Z,rho(x)).real
 assert norm(ideal-(np.eye(3)-bloch.T@bloch/32))<1e-10
 theory=np.sort(np.r_[eigvalsh(ideal),np.repeat([ev,1-ev],28),np.zeros(196)])[::-1]
 assert norm(theory-w)<1e-10
 rows.append([s,ev,l[0],l[1],l[2],norm(Q.T@U[:,:1])**2,norm(Q.T@U[:,1:2])**2])
pd.DataFrame(rows,columns='seed cross l1 l2 l3 inside1 inside2'.split()).to_csv('results/mode_split.csv',index=False)
print(np.min(rows,axis=0),np.max(rows,axis=0))
a=pd.read_csv('results/circuit.csv')
print('trajectory',abs(a.query('k==0').error.values-a.query('k==2').error.values).max())
for s in seeds:
 a0=np.random.default_rng(s).uniform(-np.pi,np.pi,6);x,M=circuit(a0)
 for j,h in enumerate(np.eye(6)*1e-5):
  assert norm((circuit(a0+h)[0]-circuit(a0-h)[0])/2e-5-M[j])<1e-9
for s in range(101,111):
 r=np.random.default_rng(5000+s);ab=r.uniform(-np.pi,np.pi,2)
 oldG,_=system(2,True)
 x=np.diag([1,1,1,-1])@unit(ab[0]*oldG[1]+ab[1]*oldG[4])[:,0]
 oldO=4*oldG[2]@oldG[5]+1.2*(oldG[0]+oldG[3])+.4*oldG[2]
 y=eigh(oldO)[1][:,0]
 print('Schmidt',s,svdvals(x.reshape(2,2))[1],svdvals(y.reshape(2,2))[1])
a=pd.read_csv('results/timing_raw.csv')
b=a.pivot(index='rep',columns='method',values='total')
print('ratio',b.Ambient/b.Direct)
print('ms',a.groupby('method').total.median()/1000)
print('paired gain', (b.Ambient-b.Direct).mean(),(b.Ambient-b.Direct).sem()*t.ppf(.975,6))
