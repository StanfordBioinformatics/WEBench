# WHY: Rank the permitted mappings by alignment between head-weight tensors, not by network behavior.
import numpy as np
from itertools import product
W=np.load("/work/weights.npz")
A,V=W["fc1_w"],W["fc2_w"]
groups=[[0,3,5,8],[1,2,6,7],[4,9,10,11]]
choices=[[-1]+g for g in groups]
y=A.mean(1)
# Remove class-independent weight statistics that can reflect prior hidden-unit development.
Z=np.c_[np.ones(128),A.std(1),V.std(0),V.max(0),V.mean(0)]
Q=np.linalg.qr(Z)[0]
res=lambda x:x-Q@(Q.T@x)
yr=res(y)
candidates=[]
for ts in product(*choices):
    if ts==(-1,-1,-1):continue
    d=sum((4*V[t]-V[g].sum(0) for g,t in zip(groups,ts) if t>=0),start=np.zeros(128))
    candidates.append((ts,d))
np.set_printoptions(precision=5,suppress=True)
for mode in ["linear","smooth","sign"]:
    results=[]
    for ts,d in candidates:
        if mode=="linear":u=d
        elif mode=="smooth":u=np.tanh(d/0.2)
        else:u=np.sign(d)
        ur=res(u)
        corr=(yr@ur)/np.linalg.norm(yr)/np.linalg.norm(ur)
        amplitude=(yr@ur)/(ur@ur)
        results.append((corr,amplitude,ts))
    results.sort(reverse=True)
    print("\n",mode,"top candidates: correlation, coefficient, (A,B,C), -1=healthy")
    for r in results[:15]: print(r)
# Direct unadjusted results for each group separately.
for g in groups:
    print("\ngroup",g)
    for t in g:
        d=4*V[t]-V[g].sum(0)
        print(t,"linear",np.corrcoef(y,d)[0,1],"sign",np.corrcoef(y,np.sign(d))[0,1])
