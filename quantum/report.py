import numpy as np,pandas as pd,matplotlib.pyplot as plt
from pathlib import Path
from scipy.stats import t
out=Path('summary');out.mkdir(exist_ok=True)
fig=Path('figures');fig.mkdir(exist_ok=True)
root=Path('formal')
def read(n):return pd.read_csv(root/n)
def aggregate(a,keys,tag):
 b=a.groupby(keys+['seed']).mean(numeric_only=True).reset_index()
 b.to_csv(out/(tag+'_seed.csv'),index=False)
 b.groupby(keys).agg(['mean','median','std']).to_csv(out/(tag+'_stats.csv'))
 return b
def paired(b,index,col,tag):
 p=b.pivot(index=index+['seed'],columns='method',values=col)
 rows=[]
 for a in ['Lie','State']:
  for m in p.columns:
   if m==a:continue
   q=(p[m]-p[a]).groupby(level=index)
   h=q.sem()*t.ppf(.975,9)
   rows.append(pd.DataFrame(dict(base=m,target=a,mean=q.mean(),median=q.median(),sd=q.std(),low=q.mean()-h,high=q.mean()+h)).reset_index())
 pd.concat(rows).to_csv(out/(tag+'_paired.csv'),index=False)
def save(n,y,x):
 plt.ylabel(y);plt.xlabel(x);plt.grid(alpha=.2);plt.legend(fontsize=8,ncol=2);plt.tight_layout()
 for ext in ['pdf','png']:plt.savefig(fig/(n+'.'+ext),dpi=180)
 plt.close()
keys=['n','mode','scale','k','method']
rows=[];count=0;worst=1;viol=0
for p in sorted(root.glob('raw*gz')):
 a=read(p.name)
 assert len(a)==50400 and a.groupby(keys).size().eq(100).all() and np.isfinite(a.select_dtypes('number')).all().all()
 count+=len(a);worst=min(worst,a.min_margin.min());viol+=a.violations.sum()
 rows.append(a.groupby(keys+['seed']).mean(numeric_only=True).reset_index())
b=aggregate(pd.concat(rows),keys,'AB')
paired(b,keys[:-1],'loss','AB')
c=read('circuit.csv.gz')
assert len(c)==21000
v=aggregate(c,['k','method'],'C')
for col in ['energy_error','loss']:paired(v,['k'],col,'C_'+col)
m=read('meta.csv')
aggregate(m,['n','k','method'],'meta')
a=b.query("n==4 and k==2")
main=a.query('scale==0.5')
print(count,worst,viol,read('audit.csv').max().to_dict())
print(main.pivot_table(index='method',columns='mode',values='loss').to_string())
print(v.query('k==2').groupby('method')[['loss','energy_error','share']].mean().to_string())
print(c.groupby('seed').energy.last().mean(),c.ground.mean(),c.groupby('seed').before.first().mean())
print(m.query("n==4 and k==2 and method=='Lie'").mean(numeric_only=True).to_dict())
for n in [2,4]:
 q=b.query("n==@n and k==2 and method=='Generator' and mode=='iso'").groupby('scale').mean(numeric_only=True)
 print(n,q[['F','bound','slack','zero','center_bound','state_bound']].to_string())
 for key in ['F','bound','center_bound','state_bound']:plt.plot(q.index,q[key],'.-',label=f'{n}q {key}')
plt.xscale('log');save('01_bounds','Root fidelity or lower bound','Update norm (isotropic, k=2)')
for method,g in a.query("mode=='iso'").groupby('method'):
 q=g.groupby('scale').loss.mean();plt.loglog(q.index,q,'.-',label=method)
save('02_scale','Mean 1 - root fidelity','Update norm (4 qubits, isotropic, k=2)')
q=read('phase.csv').query('n==4').groupby('factor').mean()
for key in ['CH','state','traceless','F']:plt.plot(q.index,q[key],'.-',label=key)
save('03_phase','Sensitivity or root fidelity','Identity scale (4 qubits)')
for method,g in b.query("n==4 and scale==0.5 and mode=='shared'").groupby('method'):
 q=g.groupby('k').loss.mean();plt.plot(q.index,q,'.-',label=method)
plt.xticks([1,2,3]);save('04_rank','Mean 1 - root fidelity','Retained dimensions (4 qubits, shared, norm 0.5)')
for i,methods in enumerate([['State','Lie','Block','Dictionary'],list(main.method.unique())]):
 main[main.method.isin(methods)].pivot_table(index='mode',columns='method',values='loss').plot.bar(rot=0)
 save('0'+str(i+5)+'_structure','Mean 1 - root fidelity','Update type (4 qubits, k=2, norm 0.5)')
v.query('k==2').groupby('method')[['loss','energy_error']].mean().plot.bar(rot=25,logy=True)
save('07_vqe','Mean error (log scale)','VQE one-step projection (k=2)')
j=b.query("mode=='iso' and scale==0.05").merge(m,on=['seed','method','n','k'])
for method,g in j.groupby('method'):plt.scatter(g.test_coverage,g.sq_loss,s=7,label=method,alpha=.6)
save('08_coverage','Mean squared-fidelity loss','Test sensitivity coverage (isotropic, norm 0.05)')
