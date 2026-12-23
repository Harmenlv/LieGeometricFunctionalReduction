from basis import *
out='trajectories/'
for seed in range(5):
 w,f,c,x,y,X,Y,train,shapes,sizes=setup('res',seed)
 for mode in ['ind','seq']:
  rng=torch.Generator().manual_seed(82300+seed)
  a=w.clone()
  batches=[]
  for i in range(100):
   if mode=='ind':a=w.clone()
   ids=train[torch.randperm(len(train),generator=rng)[:1280]]
   batches.append(ids)
   for j in ids.split(128):
    loss=nn.functional.cross_entropy(f(a.requires_grad_(),X[j]),Y[j])
    a=(a-.005*torch.autograd.grad(loss,a)[0]).detach()
   name=out+f'{mode}{seed}_{i}.pt'
   torch.save((a-w).cpu(),name+'.tmp')
   os.replace(name+'.tmp',name)
   if i%10==0:print(seed,mode,i,loss.item(),time.time())
  if mode=='ind':np.save(out+f'idx{seed}',torch.stack(batches).numpy())
  print('done',seed,mode)
