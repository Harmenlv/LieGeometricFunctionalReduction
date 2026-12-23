import pandas as pd,numpy as np
from scipy.stats import t
from pathlib import Path
Path('results').mkdir(exist_ok=True)
def pca():
 a=pd.read_csv('pca.csv')
 b=pd.read_csv('history_baseline.csv' if Path('history_baseline.csv').exists() else 'shared.csv').assign(k=5)
 c=pd.read_csv('long.csv').replace({'method':{'fit':'LR-fit'}})
 key=['seed','mode','i','k']
 assert len(a)==15000 and not a.duplicated(key+['hist','method']).any()
 assert set(a.seed)==set(range(5)) and set(a.i)==set(range(1,101)) and set(a['mode'])=={'ind','seq'}
 assert set(zip(a['hist'],a.k))=={(10,5),(10,10),(20,5),(20,10),(20,15)}
 assert np.isfinite(a.select_dtypes(include='number')).all().all()
 assert (a.bytes==np.where(a.method=='PCA',44696248,184140)*a.k).all()
 v=a.query('hist==10 and k==5').merge(b,on=key+['method'],validate='1:1')
 assert len(v)==3000
 print('prior replication',v.assign(dev=(v.rmse_x-v.rmse_y).abs()).groupby('method').dev.agg(['mean','max']))
 r=pd.concat([b,c]).query("method in ['LR','LR-fit']").pivot(index=key,columns='method',values='rmse')
 z=a.pivot(index=key+['hist'],columns='method',values='rmse').reset_index().join(r,on=key)
 assert len(z)==5000 and z.notna().all().all()
 p=z.drop(columns='i').groupby(['hist','k','mode','seed']).mean().reset_index()
 p.to_csv('results/pca_seed.csv',index=False)
 out=[]
 for (h,k,m),g in p.groupby(['hist','k','mode']):
  assert len(g)==5
  for x,y in [('LR-PCA','LR'),('PCA-fit','LR-fit'),('PCA-fit','LR'),('PCA','LR')]:
   d=g[x]-g[y];u=d.mean();e=t.ppf(.975,4)*d.sem()
   out.append([h,k,m,x,y,g[x].mean(),g[y].mean(),u,u-e,u+e,int((d>0).sum())])
 q=pd.DataFrame(out,columns='H k mode A B avgA avgB diff lo hi winsB'.split())
 q.to_csv('results/pca_ci.csv',index=False)
 print(q.query("H==20 and (A=='LR-PCA' or B=='LR-fit')").round(6).to_string(index=False))
def cost():
 a=pd.read_json('cost.jsonl',lines=True)
 assert len(a)==15 and not a.duplicated(['method','seed','start']).any()
 assert set(map(tuple,a[['seed','method','start']].values))=={(s,m,j) for s in range(5) for m,j in [('mf',0),('mf',1),('dual',0)]}
 assert a.overlap.min()>.9999 and a.residual.max()<1e-4
 a['jvp_ms']=a.jvp*1000/24;a['vjp_ms']=a.vjp*1000/24
 b=a.groupby(['method','seed']).mean(numeric_only=True).drop(columns='start')
 b.to_csv('results/solver_seed.csv')
 print(b.groupby(level=0).mean().T)
 print('min overlap, max residual',a.overlap.min(),a.residual.max())
 d=b.total.unstack('method');print(d, (d.dual/d.mf).mean())
if Path('pca.csv').exists():pca()
if Path('cost.jsonl').exists():cost()


