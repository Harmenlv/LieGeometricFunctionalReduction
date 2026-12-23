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
for name,tag in [('C-MAPSS','cmapss'),('MiniBooNE','miniboone'),('CASP','casp')]:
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
   for stream in ([900000*s+i,20000000+100000*s+i] if i==0 else [20000000+100000*s+i]):
    Q=a.random_basis(len(w),20,stream,w.dtype)
    for k in [1,3,5,8,10,15]:
     p=a.project_update(z,Q[:,:k])
     f=float(a.functional_rmse(model,w+z,w+p,x))
     if stream<20000000:
      reference_rmse=orig.query("seed==@s and direction_id==@i and k==@k and method=='Random Subspace'").test_functional_rmse.iloc[0]
      assert abs(f-reference_rmse)<1e-6,(name,s,k,f,reference_rmse)
     else:rows.append(dict(dataset=name,seed=s,i=i,k=k,stream=stream,rmse=f,mse=f*f,linear=float(a.jacobian_energy(j,z-p))))
 df=pd.DataFrame(rows);df.to_csv(out/'draws.csv',index=False)
 y=df.query('dataset==@name and k==5').groupby('seed').mean(numeric_only=True)
 spec=orig.query("method=='Spectral' and k==5").groupby('seed').test_functional_rmse.mean()
 diff=(y.rmse-spec)*1000
 print(name,y.rmse.mean()*1000,y.rmse.std()*1000,100*(1-spec.mean()/y.rmse.mean()),t.interval(.95,9,loc=diff.mean(),scale=diff.sem()),y.linear.mean()*1e6,y.mse.mean()*1e6,y.mse.sem()*1e6,flush=True)
