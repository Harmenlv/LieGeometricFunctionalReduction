from model import *
import pandas as pd
from pathlib import Path
O=target(0);ground=eigvalsh(O)[0]
Z=coord(np.array([V@g@V.conj().T/np.sqrt(2) for g in pa]))
rows=[]
for s in range(201,211):
 for name in ['random_refresh','sector','tie_gradient','exchange_static','raw_edges','sector_static','sector_random_refresh']:
  x=psi(s);r=np.random.default_rng(s);first=101;peak=0
  for i in range(1,101):
   z=-.45*gradient(x,O)
   if name=='tie_gradient':p=z
   else:
    if name=='random_refresh':U=Q@np.linalg.qr(r.normal(size=(12,2)))[0]
    if name=='sector_random_refresh':U=Z@np.linalg.qr(r.normal(size=(3,2)))[0]
    if name=='raw_edges':U=Q[:,:3]
    if name=='sector':U=Z
    if name=='sector_static':U=Z[:,:2]
    if name=='exchange_static' and i==1:
     M=Q.T@tangent(x);U=Q@eigh(M@M.T)[1][:,-2:]
    p=U@(U.T@z)
   x=evolve(x,mat(p));x/=norm(x)
   peak=max(peak,norm(x-P@x)**2)
   if cost(x,O)-ground<=1e-6:first=min(first,i)
  rows.append([s,name,cost(x,O)-ground,peak,first,int(cost(x,O)-ground<=1e-6)])
a=pd.DataFrame(rows,columns='seed method error maxleak first_or101 success'.split())
a.to_csv('controls.csv',index=False);print(a.groupby('method').mean().to_string())
b=pd.concat([pd.read_csv(p) for p in Path('formal').glob('*.csv')])
print('margins',[(b.F-b[j]).min() for j in ['original','center','statebound']],(b.cumulative-b.leak).min(),abs(b.density**2-2*(1-b.F2)).max())
print(b.query("protocol=='B' and method=='Exchange' and k==2 and eps==0 and seed>0").groupby('seed').leak.max().max())
print(b.query("eps==0 and k==2 and seed<0 and step==100 and protocol=='B'").pivot(index='method',columns='seed',values='error'))
print(b.query("protocol=='A' and method=='Exchange' and seed>0 and step==1").groupby('eps')[['eta','loss','coverage']].mean())
print(b.query("protocol=='B' and eps==0 and k==2 and step==100 and seed>0").groupby('method').cumulative.mean())
