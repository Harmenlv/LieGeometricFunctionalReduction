import sys
sys.path.insert(0,'src')
from main import *
rows=[]
for s in seeds:
 x=psi(s)
 for e in cfg['fields']:
  H=target(e)
  for i in range(100):
   g=rawgrad(x,H);p=coord([g])[:,0]
   direct=step(B,x,H)
   full=evolve(x,-.45*g)
   rows.append([s,e,i,norm(p-Q@(Q.T@p)),norm((np.eye(16)-P)@full),norm(direct-P@direct),norm(rho(full)-rho(direct))])
   x=direct
  x=psi(s)
a=pd.DataFrame(rows,columns='seed field step outside full_leak_amplitude direct_leak_amplitude distance'.split())
a.to_csv('results/controls.csv',index=False)
print(a.groupby('field').max().to_string())
assert a.direct_leak_amplitude.max()<1e-11 and a.query('field==0').distance.max()<1e-11
assert a.query('field>0').distance.max()>1e-3
print('DONE')
