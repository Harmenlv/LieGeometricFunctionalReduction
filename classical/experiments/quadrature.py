import torch,sys,json,time
from pathlib import Path
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
import experiments.path_resolution_ablation as m
s=json.loads((root/'configs/path_resolution_ablation.json').read_text())
s['datasets']={'CASP':dict(config='configs/casp_full.json',checkpoint_dir='results/casp_v3')}
m.COLORS['CASP']='#118966'
p=Path('11E_casp_quadrature')
p.mkdir(exist_ok=True)
(p/'settings.json').write_text(json.dumps(s,indent=2))
def exact(model,t,x):
 a,b,c,d=t.split([64*x.shape[1],64,64,1])
 h=(x@a.view(64,-1).T+b).tanh()
 u=(1-h*h)*c
 return torch.cat([(u[:,:,None]*x[:,None,:]).flatten(1),u,h,torch.ones_like(h[:,:1])],1)
m.empirical_output_jacobian=exact

t=time.time()
rows=m.run_dataset('CASP',s['datasets']['CASP'],s,None,None)
m.summarize(rows,s,p)
print(time.time()-t)

