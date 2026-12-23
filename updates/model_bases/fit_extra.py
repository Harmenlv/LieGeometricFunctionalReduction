from train import *
_,_,_,_,X,Y,t=torch.load('small.pt',weights_only=False)
a,b=X[t].cuda(),Y[t].cuda()
for name,width in [('medium',256),('large',768)]:
 for seed in range(1,10):
  torch.manual_seed(seed)
  layers=[]
  for j in range(3):layers.extend([nn.Linear(50 if not j else width,width),nn.GELU()])
  m=nn.Sequential(*layers,nn.Linear(width,1)).cuda()
  opt=torch.optim.AdamW(m.parameters(),lr=.001)
  for epoch in range(12):
   for i in torch.randperm(len(t),device='cuda').split(2048):
    opt.zero_grad()
    loss=nn.functional.binary_cross_entropy_with_logits(m(a[i]).flatten(),b[i])
    loss.backward()
    opt.step()
  torch.save(m.state_dict(),f'model_bases/{name}{seed}.pt')
  print(name,seed,loss.item())
