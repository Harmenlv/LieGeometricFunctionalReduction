import torch,torchvision as tv,time,os
from torch import nn
torch.set_num_threads(5)
def model():
 m=tv.models.resnet18(num_classes=10)
 m.conv1=nn.Conv2d(3,64,3,1,1,bias=False)
 m.maxpool=nn.Identity()
 for l in m.modules():
  if isinstance(l,nn.ReLU):l.inplace=False
 return m.cuda()
def data(train):
 d=tv.datasets.CIFAR10('.',train=train)
 x=torch.tensor(d.data,device='cuda').permute(0,3,1,2).float()/255
 return ((x-torch.tensor([.4914,.4822,.4465],device='cuda')[None,:,None,None])/torch.tensor([.247,.243,.262],device='cuda')[None,:,None,None]).contiguous(),torch.tensor(d.targets,device='cuda')
def split():
 return torch.randperm(50000,generator=torch.Generator().manual_seed(2026))
if __name__=='__main__':
 import argparse
 parser=argparse.ArgumentParser()
 parser.add_argument('--seed', type=int, choices=range(5), default=0)
 seed=parser.parse_args().seed
 prefix=('model_bases/' if seed>=3 else '')+(f's{seed}_' if seed else '')
 torch.manual_seed(seed)
 x,y=data(True)
 idx=split()[2000:]
 x,y=x[idx],y[idx]
 x=nn.functional.pad(x,(4,)*4,mode='reflect')
 m=model().to(memory_format=torch.channels_last)
 opt=torch.optim.SGD(m.parameters(),lr=.1,momentum=.9,weight_decay=.0005)
 sched=torch.optim.lr_scheduler.OneCycleLR(opt,.18,epochs=12,steps_per_epoch=188,pct_start=.2)
 t=time.time()
 for e in range(12):
  m.train()
  correct=0
  for i in torch.randperm(len(x),device='cuda').split(256):
   a,b=torch.randint(9,(2,)).tolist()
   z=x[i,:,a:a+32,b:b+32]
   z=torch.where(torch.rand(len(i),1,1,1,device='cuda')<.5,z.flip(3),z).contiguous(memory_format=torch.channels_last)
   opt.zero_grad(set_to_none=True)
   with torch.autocast('cuda',dtype=torch.bfloat16):
    o=m(z)
    loss=nn.functional.cross_entropy(o,y[i])
   loss.backward()
   opt.step()
   sched.step()
   correct+=(o.argmax(1)==y[i]).sum()
  print(e+1,correct.item()/len(x),time.time()-t)
  if e in (3,7,11):torch.save(m.state_dict(),prefix+'res%d.pt'%(e+1))
