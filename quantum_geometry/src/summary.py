from main import *
from pathlib import Path
from scipy.stats import t
import matplotlib.pyplot as plt
def read(n):return pd.read_csv('results/'+n+'.csv')
def ci(a):
 return (a.mean(),a.median(),a.std(),a.mean()-a.sem()*t.ppf(.975,len(a)-1),a.mean()+a.sem()*t.ppf(.975,len(a)-1))
a=read('shared')
print(a.query("method=='Exchange' and k==2 and mode=='exchange' and split=='test'").mean(numeric_only=True))
rows=[]
for key,b in a.groupby(['mode','split','k']):
 table=b.pivot(index='seed',columns='method',values='loss')
 for m in table:
  rows.append([*key,m,*ci(table[m]),*ci(table[m]-table.Exchange)])
df=pd.DataFrame(rows,columns='mode split k method mean median sd lo hi diff meddiff sddiff low high'.split())
df.to_csv('results/shared_stats.csv',index=False)
print(df.query("mode=='exchange' and split=='test'").to_string(index=False))
c=read('circuit');c['ok']=c.error<=1e-6
print(c.query('step==100').groupby('k')[['error','ok','leak']].mean())
print(c.groupby('k').gradient_loss.max())
print(c.query('ok').groupby(['k','seed']).step.min().groupby('k').mean())
print(read('degeneracy_analysis').max())
print(read('timing_raw').groupby('method').median().to_string())
print(read('timing_raw').groupby('method').total.quantile([.25,.75]).unstack())
z=read('fair_baselines').pivot(index='seed',columns='method',values='error')
pd.DataFrame({m:ci(z[m]-z.Direct) for m in z},index=['mean','median','sd','low','high']).T.to_csv('results/fair_ci.csv')
def savefig(name):
 plt.tight_layout()
 for ext in ['png','pdf']:plt.savefig('figures/'+name+'.'+ext,dpi=180)
 plt.close()
fig,axes=plt.subplots(1,2,figsize=(10,3.6))
for ax,k in zip(axes,[1,2]):
 b=df.query("mode=='exchange' and split=='test' and k==@k").sort_values('mean')
 ax.barh(b.method,b['mean']*1000,color=['#20786f' if m in ['Exchange','Logic'] else '#6198bd' for m in b.method],xerr=(b.hi-b['mean'])*1000)
 ax.set(xlabel='Mean root infidelity (× 0.001)',title=f'Held-out states, k = {k}')
savefig('shared')
fig,ax=plt.subplots(figsize=(7,3.8))
for k,n in [(0,'Full'),(1,'Rank 1'),(2,'Rank 2')]:
 y=c[c.k==k].groupby('step').error.mean()
 ax.semilogy(y.clip(lower=1e-14),label=n,ls='--' if k==2 else '-')
ax.legend();ax.set(xlabel='VQE iteration',ylabel='Mean energy gap')
savefig('circuit')
b=read('timing_raw').groupby('method').total.quantile([.25,.5,.75]).unstack()/1000
b=b.sort_values(.5)
plt.barh(b.index,b[.5],xerr=np.array([b[.5]-b[.25],b[.75]-b[.5]]),color='#28798b')
plt.xlabel('100 steps (ms), median and interquartile range')
savefig('cost')
