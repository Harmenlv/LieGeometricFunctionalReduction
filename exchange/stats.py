from model import *
from pathlib import Path
import pandas as pd,matplotlib.pyplot as plt
from scipy.stats import t
out=Path('summary');out.mkdir(exist_ok=True)
fig=Path('figures');fig.mkdir(exist_ok=True)
a=pd.concat([pd.read_csv(p) for p in Path('formal').glob('*.csv')],ignore_index=True)
print(len(a))
assert len(a)==60*2200+20*600+12*1650
idx=['seed','eps','k','method']
b=a.query("protocol=='B'").copy()
b['hit']=b.step.where(b.error<=1e-6)
last=b[b.step==100].set_index(idx).copy()
last['first']=b.groupby(idx).hit.min()
last['success']=last.error<=1e-6
last['failure']=1-last.success
last['maxleak']=b.groupby(idx).leak.max()
last['total_ms']=b.groupby(idx)[['build_us','select_us','encode_us','exp_us']].sum().sum(axis=1)/1000
last.reset_index().to_csv(out/'final.csv',index=False)
def agg(data,cols,name):
 y=data[data.seed>0].groupby(['seed']+cols+['method']).mean(numeric_only=True).reset_index()
 y.to_csv(out/(name+'_seed.csv'),index=False)
 y.groupby(cols+['method']).agg(['mean','std','median']).to_csv(out/(name+'_stats.csv'))
 z=[]
 for metric in ['loss','leak','error','coverage','task_error','total_ms','maxleak','success']:
  if metric not in y:continue
  p=y.pivot(index=['seed']+cols,columns='method',values=metric).astype(float)
  for m in p:
   if m=='Exchange':continue
   g=(p[m]-p.Exchange).groupby(level=cols)
   h=g.sem()*t.ppf(.975,9)
   z.append(pd.DataFrame(dict(metric=metric,base=m,mean=g.mean(),sd=g.std(),median=g.median(),lo=g.mean()-h,hi=g.mean()+h)).reset_index())
 pd.concat(z).to_csv(out/(name+'_paired.csv'),index=False)
 return y
f=agg(last.reset_index(),['eps','k'],'closed')
v=agg(a.query("protocol=='A'"),['eps','k'],'paired_step')
p=a.query("protocol=='probe'").copy();p.delta=p.delta.round(4)
q=agg(p,['delta'],'probe')
b=b.query('seed>0 and k==2')
primary=f.query('eps==0 and k==2').groupby('method').mean(numeric_only=True)
print(primary[['error','maxleak','success','first','total_ms','groundF']].to_string())
print(v.query('eps==0').groupby('method')[['loss','coverage','leak']].mean().to_string())
print(f.query("method=='Exchange'").groupby(['eps','k'])[['error','sector_error','maxleak']].mean())
print(q.query('delta==1').groupby('method')[['leak','loss','localbound']].mean())
print(last.reset_index().query("method=='Full'").error.max())
print(f.query("eps==0 and k==2 and method=='Exchange'").gap.min())
def plot(n,y,x,log=False):
 if log:plt.yscale('log')
 plt.xlabel(x);plt.ylabel(y);plt.grid(alpha=.2);plt.legend(fontsize=8,ncol=2);plt.tight_layout()
 for ext in ['png','pdf']:plt.savefig(fig/(n+'.'+ext),dpi=170)
 plt.close()
names=['Exchange','State','Block','Collective','Fixed','ExRandom','Dictionary','Full']
def curves(df,x,y,n,label,xlabel,log=True):
 for name,g in df[df.method.isin(names)].groupby('method'):
  val=g.groupby(x)[y].mean()
  plt.plot(val.index,val.clip(lower=1e-14) if log else val,label=name,marker='o' if len(val)<10 else None,ms=4)
 plot(n,label,xlabel,log)
curves(b.query('eps==0'),'step','leak','01_leak','Singlet leakage','Closed-loop step')
pd.read_csv('spectrum.csv').groupby('method')[['l1','l2','l3']].mean().plot.bar(rot=15);plot('02_spectrum','State sensitivity eigenvalue','Generator space')
curves(b.query('eps==0'),'step','error','03_closed','Energy above ground','Closed-loop step')
curves(f.query('eps==0 and method in ["State","Exchange","Fixed","ExRandom","Block"]'),'k','error','04_rank','Final energy error','Retained coefficients')
for name,g in q.query('delta==1').groupby('method'):
 plt.scatter(g.loss.mean(),max(1e-14,g.leak.mean()),label=name)
plot('05_trade','Singlet leakage','Mean 1 - root fidelity (unit probe)',True)
curves(f.query('k==2'),'eps','error','06_break','Final energy error','Local field strength')
for name,g in a.query("protocol=='A' and seed>0 and step<=5 and method in ['Exchange','State','Block']").groupby('method'):
 plt.scatter(g.eta,g.loss,s=6,alpha=.45,label=name)
plot('07_eta','One-step 1 - root fidelity','Exchange fraction of full update')
curves(b.query('eps==0 and method in ["Exchange","ExRandom","Fixed","ExFull"]'),'step','error','08_ablate','Energy above ground','Closed-loop step')
curves(q.query("method in ['State','Block','Full']"),'delta','leak','09_leak_bound','Observed leakage','Probe norm')
plt.close()
for name,g in q.query("method in ['State','Block','Full']").groupby('method'):
 r=g.groupby('delta').mean(numeric_only=True)
 line=plt.loglog(r.index,r.leak,'o-',label=name)[0]
 plt.loglog(r.index,r.localbound,'--',color=line.get_color(),label=name+' bound')
plot('09_leak_bound','Leakage probability','Probe norm',True)
primary[['total_ms']].plot.bar(rot=35);plot('10_cost','Timed kernel sum (ms)','100 steps, 255 directions per step')
