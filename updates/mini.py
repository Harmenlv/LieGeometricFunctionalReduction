from train import *
import numpy as np
torch.manual_seed(0)
t,c,v,e=[np.load('split.npz')[k] for k in 'tcve']
x=np.loadtxt('MiniBooNE_PID.txt',skiprows=1,dtype=np.float32)
z=x[t].astype(float)
X=torch.tensor(((x-z.mean(0))/z.std(0)).astype(np.float32))
Y=(torch.arange(len(x))<36499).float()
def take(a,n,s):
 return a[torch.randperm(len(a),generator=torch.Generator().manual_seed(s))[:n].numpy()]
for kind,width,depth in [('small',64,1),('medium',256,3),('large',768,3)]:
 layers=[]
 for j in range(depth):layers.extend([nn.Linear(50 if not j else width,width),nn.Tanh() if depth==1 else nn.GELU()])
 m=nn.Sequential(*layers,nn.Linear(width,1)).cuda()
 if depth==1:
  nn.utils.vector_to_parameters(torch.load('theta_seed_0.pt',weights_only=True,map_location='cuda'),m.parameters())
 else:
  opt=torch.optim.AdamW(m.parameters(),lr=.001)
  a,b=X[t].cuda(),Y[t].cuda()
  for epoch in range(12):
   for i in torch.randperm(len(t),device='cuda').split(2048):
    opt.zero_grad()
    loss=nn.functional.binary_cross_entropy_with_logits(m(a[i]).flatten(),b[i])
    loss.backward()
    opt.step()
 ids=take(e,1024,50000)
 torch.save((m.cpu(),X[take(c,512,40000)],X[ids],Y[ids],X,Y,torch.tensor(t)),kind+'.pt')
 print(kind)
