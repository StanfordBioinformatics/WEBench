# WHY: Bootstrap spatial blocks and downstream rows to assess stability of the weight-only fault localization.
import numpy as np
from itertools import combinations
s=np.load("/work/source.npz"); A=s["W1"].reshape(12,28,28); B=s["W2"]
sets=np.array(list(combinations(range(12),3)))
pairs=np.array(list(combinations(range(12),2)))
keep=np.array([[(i not in q and j not in q) for i,j in pairs] for q in sets],dtype=float)
rng=np.random.default_rng(62831)
def ranks(K,L):
    x=K[pairs[:,0],pairs[:,1]];y=L[pairs[:,0],pairs[:,1]]
    n=keep.sum(1)
    sx=keep@x;sy=keep@y
    vx=keep@(x*x)-sx*sx/n;vy=keep@(y*y)-sy*sy/n
    r=(keep@(x*y)-sx*sy/n)/np.sqrt(np.maximum(vx*vy,1e-20))
    return r
def gram(X):
    G=X@X.T
    return G/np.sqrt(np.outer(np.diag(G),np.diag(G)))
blocks=[]
for y in range(0,28,4):
    for x in range(0,28,4):
        blocks.append(np.array([28*i+j for i in range(y,y+4) for j in range(x,x+4)]))
blocks=np.array(blocks)
count=np.zeros(len(sets)); mean=np.zeros(len(sets))
for t in range(4000):
    pp=blocks[rng.integers(0,len(blocks),len(blocks))].ravel()
    rr=rng.integers(0,64,64)
    K=gram(A.reshape(12,-1)[:,pp])
    L=gram(B[rr].T)
    z=ranks(K,L)
    count[np.argmax(z)]+=1
    mean+=z
top=np.argsort(count)[::-1][:15]
print("bootstrap winners",[(sets[i].tolist(),int(count[i]),round(mean[i]/4000,3)) for i in top])
rowcounts=np.zeros(12)
for q,c in zip(sets,count):
    rowcounts[q]+=c
print("per-unit inclusion",np.round(rowcounts/4000,3))
np.savez("/work/localization_bootstrap.npz",sets=sets,count=count,mean=mean/4000,rowcounts=rowcounts)
