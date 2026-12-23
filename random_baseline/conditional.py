from pathlib import Path
import sys,os,json,torch,numpy as np,pandas as pd
from scipy.stats import t
root=Path(sys.argv[1])
sys.path.insert(0,str(root))
import experiments.structure_ablation as a
torch.set_num_threads(2)
out=Path(__file__).resolve().parent
os.chdir(root)
rows=[]
for name,tag in [('CASP','casp')]:
 folder=root/'results'/(tag+'_v3')
 cfg=json.load(open(folder/'resolved_protocol.json'))
 model,data=a.load_problem(name,cfg)
 orig=pd.read_csv(folder/'direction_level_results.csv')
 for s in range(10):
  w=torch.load(folder/f'theta_seed_{s}.pt',map_location='cpu',weights_only=True)
  x=a.deterministic_subset(data['test'][0],1024,50000+s)
  m=x.shape[1]*64
  h=torch.tanh(x@w[:m].view(64,-1).T+w[m:m+64])
  u=(1-h*h)*w[-65:-1]
  j=torch.cat(((u[:,:,None]*x[:,None,:]).flatten(1),u,h,torch.ones(len(x),1)),1)
  for i in range(20):
   z=torch.randn(len(w),generator=torch.Generator().manual_seed(100000*s+i))
   z=z/z.norm()*.01
   n=len(w);m=n-5
   a2=m*(m+2)/(n*(n+2));b2=(m/n-a2)/(n-1)
   rows.append([s,i,(a2-b2)*float((j@z).square().mean())+b2*.0001*float(j.square().sum()/len(x))])
df=pd.DataFrame(rows,columns=['seed','i','conditional'])
df.to_csv(out/'conditional.csv',index=False)
print(df.conditional.mean(),df.conditional.sem(),df.groupby('seed').conditional.mean().sem())