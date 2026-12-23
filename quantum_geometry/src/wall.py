from main import *
def batch(m,s):
 x=psi(s);t=tick()
 W=(basis0(x).T@B.reshape(12,-1)).reshape(2,16,16) if m=='Static' else None
 for _ in range(100):x=method(x,m,None,W)[0]
 return (tick()-t)/1e6
rows=[];r=np.random.default_rng(660)
methods=['Full','Direct','Ambient','Logic','Static','ExFull','State']
for m in methods:batch(m,81)
for rep in range(7):
 for m in r.permutation(methods):
  a=batch(m,401+rep)
  rows.append([rep,m,a])
d=pd.DataFrame(rows,columns=['rep','method','wall_ms']);d.to_csv('results/wall.csv',index=False)
print(d.groupby('method').wall_ms.quantile([.25,.5,.75]).unstack())
for name,M in [('Ambient',G),('Direct',B)]:
 times=[]
 for j in range(501):
  x=psi(401+j%20);t=tick();T=horizontal(M,x);t1=tick()
  h=O@x;g=np.sqrt(2)*T@np.concatenate((h.real,h.imag))
  if name=='Ambient':g=Q.T@g
  t2=tick()
  if name=='Ambient':T=Q.T@T
  C=T@T.T
  times.append(np.diff([t,t1,t2,tick()])/1e3)
 print(name,np.median(times[1:],axis=0))
