from basis import *
for s in range(5):
 w,f,c,*rest=setup('res',s)
 B,L,meta=basis(w,f,c,rest[-1])
 torch.save((B,L),f'mixtures/r{s}.tmp')
 os.rename(f'mixtures/r{s}.tmp',f'mixtures/r{s}.pt')
 print('ready',s)
