from tables import get,tab,ds
import numpy as np
from scipy.stats import t as student
x=get('T5_shared').query("k==5 and ref=='LR'")
rows=[]
for m,title,mb in [('Zero','Reference','0'),('Dense','Dense Spectral','223.4812'),('PCA','Shared PCA','223.4812'),('LR-PCA','Factored PCA','0.9207'),('PCA-fit','Factored PCA with fit','0.9207'),('LR','LR-Spectral','0.9207'),('fit','LR-Spectral with fit','0.9207')]:
 z=x[x.method==m].set_index('mode')
 row=[title,mb]
 for k in ['ind','seq']:
  v=z.loc[k]
  row.extend([f'{v["mean"]:.5f}',f'[{v.lo:.4f}, {v.hi:.4f}]' if m!='LR' else '---'])
 rows.append(row)
tab('pca',r'Shared representations for 100 records at $k=5$.',['Representation','MB','Indep.',r'95\% CI','Seq.',r'95\% CI'],rows,r'MB counts stored directions and coefficients. Each interval estimates row minus basic LR-Spectral in logit RMSE. Fitted encoders access the complete calibration response.')
x=get('fair_baselines')
rows=[]
for m,title in [('Full','Full gradient'),('ExFull','Full exchange'),('Direct','Exchange Lie-Spectral'),('Static','Initial exchange plane'),('Refresh','Random exchange per step'),('State','State Spectral (solver basis)'),('Haar','Random positive plane'),('Task','Gradient-aligned direction'),('Logic','Logical gradient')]:
 z=x[x.method==m]
 err=z.error.mean()
 rows.append([title,r'$<10^{-14}$' if abs(err)<1e-14 else (f'${err*1e11:.2f}\\times10^{{-11}}$' if m=='Refresh' else f'{err:.6f}'),f'{z.peak.mean():.4f}',str(z.success.sum())+'/20',f'{z["first"].mean():.1f}' if z.success.sum() else '---'])
tab('opt','Closed-loop energy minimization from random singlet states.',['Update rule','Final error','Peak leakage','Success','First hit'],rows,r'Energy error is the mean excess above the ground energy at step 100. Leakage is the mean trajectory maximum of $\|(I-\Pi)\psi\|^2$. First hit uses the $10^{-6}$ tolerance. Random positive planes are drawn inside the full positive cluster. The gradient-aligned control uses the objective.')
for filename,group,value,unit in [('seed10',['mode','k'],'rmse','LR'),('shared',['mode','split','k'],'loss','Exchange')]:
 x=get(filename)
 for key,b in x.groupby(group):
  z=b.pivot(index='seed',columns='method',values=value)
  if filename=='shared':y=get('shared_stats').query('mode==@key[0] and split==@key[1] and k==@key[2]')
  else:y=get('T5_shared').query("mode==@key[0] and k==@key[1] and ref=='LR'")
  for _,v in y.iterrows():
   delta=z[v.method]-z[unit]
   h=student.ppf(.975,len(delta)-1)*delta.sem()
   assert np.allclose([z[v.method].mean(),delta.mean()-h,delta.mean()+h],[v['mean'],v.low if filename=='shared' else v.lo,v.high if filename=='shared' else v.hi],atol=1e-10)
print('Paired intervals verified')
x=get('theory_checks')
assert len(x)==60 and np.allclose(x.delta,x.identity) and (x.delta<=x.upper+1e-9).all()
x=get('circuit')
assert abs(x.query('k==0').error.values-x.query('k==2').error.values).max()<3.78e-15
print('Representation losses and circuit checked')
