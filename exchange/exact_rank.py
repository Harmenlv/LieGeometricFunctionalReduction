# 4 E = 2 Swap - I. Independent word minors modulo a prime imply independence over Q.
import numpy as np
p=1009
I=np.eye(16,dtype=np.int64)
edges=[2*I.reshape(2,2,2,2,16).swapaxes(i,i+1).reshape(16,16)-I for i in range(3)]
basis={};words=[]
def add(a,word):
 v=a.flatten()%p
 for j,u in basis.items():v=(v-v[j]*u)%p
 if v.any():
  j=int(np.flatnonzero(v)[0]);basis[j]=v*pow(int(v[j]),-1,p)%p;words.append((a%p,word))
for i,a in enumerate(edges):add(a,str(i+1))
for a,word in words:
 for b,label in words.copy():add(a@b-b@a,'['+word+','+label+']')
print(len(words),[w for a,w in words],list(basis))
assert len(words)==12
