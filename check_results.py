from pathlib import Path as P
import numpy as np,pandas as pd
from scipy.stats import t
u=P(__file__).resolve().parent
b=u

def g(n):return pd.read_csv(b/'figure_scripts/data'/f'{n}.csv')
def ci(x):return np.round(x.mean()+np.array([-1,1])*t.ppf(.975,len(x)-1)*x.sem(),8)
r=pd.read_csv(b/'random_baseline/draws.csv')
assert (r.stream==20000000+100000*r.seed+r.i).all()
for code,name in zip(['cmapss','miniboone','casp'],['C-MAPSS','MiniBooNE','CASP']):
 a=pd.read_csv(u/'inputs'/f'{code}.csv')
 v=a.pivot_table(index=['seed','k'],columns='method',values='test_functional_rmse')
 v['Random Subspace']=r[r.dataset==name].groupby(['seed','k']).rmse.mean()
 v=v.drop(columns='Full Update')
 assert v.shape==(60,5) and not v.isna().any().any()
 w=v.groupby(level='k').mean()
 print(name,w.to_string(),(1-w.Spectral.loc[5]/w['Random Subspace'].loc[5])*100)
 print(w.idxmin(axis=1).tolist());assert (w.idxmin(axis=1)=='Spectral').all()
 for m in v:
  z=v.xs(5,level=1);print(m,ci(z[m]-z.Spectral))
z=g('theory_checks')
print('loss',len(z),abs(z.delta-z.identity).max(),(z.delta-z.upper).max())
print(g('independent').query('n==512').groupby('dataset')[['proj','excess_relative']].mean())
z=g('path_raw').query("kind=='iso'")
print('paths',len(z),(z.D-z.L21-z.quad_bound).max())
print(z.query("scale==1").groupby('dataset')[['ratio','relative']].agg(['mean','median','max']))
print(g('T7_task').query("kind=='iso' and scale in [0.1,1] and method in ['Reference','Full','Spectral']")[['dataset','scale','method','metric']])
print(g('large_scale').query("mode=='multi' and comparison in ['k5','k15']").pivot(index=['model','comparison'],columns='method',values='rmse').to_string())
z=g('solver_seed')
print('solver',z.overlap.min(),z.groupby('method').total.mean(),z.residual.max(),z.peak.max())
z=g('equivalence').query('k==5 and r==1')
a=g('mix').query("model=='res' and method=='Spectral' and alpha==1").function_rmse.mean()
print('dev',a,z.rmse.mean(),100*(z.rmse.mean()/a-1),11173962*20/918700,11173962*4/918720)
for (mode,k),a in g('seed10').groupby(['mode','k']):
 p=a.pivot(index='seed',columns='method',values='rmse')
 print(mode,k,p.mean().round(7).to_dict(),ci(p.Greedy-p.LR),100*(1-p.LR.mean()/p.Greedy.mean()))
 if k==5: print('PCA',ci(p['LR-PCA']-p.LR))
q=g('bound_rows')
print('bounds',len(q),q.groupby('method')[['F','bound','center_bound','cosine','state_bound']].mean(),(q[['bound','center_bound','cosine','state_bound']].max(axis=1)-q.F).max())
for mode,a in g('shared').query("split=='test' and k==2").groupby('mode'):
 p=a.pivot(index='seed',columns='method',values='loss')
 print(mode,len(p),100*(1-p.Exchange.mean()/p.State.mean()))
 for m in p: print(m,p[m].mean(),ci(p[m]-p.Exchange))
print(g('wall').groupby('method').wall_ms.median())
print(g('circuit').query('step==100').groupby('k').error.mean())
a,b1,c=[np.zeros((16,16),dtype=np.int64) for _ in range(3)]
for j,M in enumerate([a,b1,c]):
 for i in range(16):
  k=list(format(i,'04b'));k[j],k[j+1]=k[j+1],k[j]
  M[int(''.join(k),2),i]+=2;M[i,i]-=1
def C(a,b):return a@b-b@a
x,y=C(a,b1),C(b1,c)
basis={}
for m in [a,b1,c,x,y,C(b1,x),C(c,x),C(c,y),C(c,C(b1,x)),C(x,y),C(x,C(c,x)),C(x,C(c,y))]:
 v=m.flatten()%1009
 for j,q in basis.items():v=(v-v[j]*q)%1009
 j=np.flatnonzero(v)[0];basis[j]=v*pow(int(v[j]),-1,1009)%1009
print('pivots',list(basis))

z=g('circuit').pivot(index=['seed','step'],columns='k',values='error')
print('max energy trajectory difference',abs(z[0]-z[2]).max())
print('inside2 max',g('mode_split').inside2.max())
print('identity',g('phase').groupby('factor')[['state','F']].mean())
a=g('spectral_prediction').groupby(['dataset','method']).mean()
print('MSE x 1e6',a[['cal','test_fixed','linear','actual']]*1e6)
assert np.allclose(a.xs('Random Subspace',level=1).actual,r[r.k==5].groupby('dataset').mse.mean(),atol=1e-15)
print(g('T8_Table4').iloc[2:,[0,1,2,3,4,9]].to_string(index=False))
v=pd.concat([g('budget'),g('long')])
assert (g('budget').bytes<=g('budget').k*9207//5).all()
w=v.groupby(['mode','k','method','seed']).rmse.agg(['mean','size'])
assert (w['size']==100).all()
err=w['mean']-g('seed10').set_index(['mode','k','method','seed']).rmse.reindex(w.index)
assert not err.isna().any()
print('k=10 and 15 records',len(v),'max seed error',abs(err).max())
print('direct',g('quantum_equivalence')[['C','gradient','projector']].abs().max())
