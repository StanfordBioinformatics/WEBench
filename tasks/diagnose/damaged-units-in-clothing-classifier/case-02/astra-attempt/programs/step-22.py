# WHY: Inspect bounded candidate weight designs and their spatial patterns without running any network.
import numpy as np
from scipy.ndimage import gaussian_filter
z=np.load("/work/source.npz");A=z["W1"];V=z["W2"]
good=np.array([0,2,4,6,7,8,9,10,11]);bad=np.array([1,3,5])
K=V.T@V;K/=np.trace(K)/12
d,U=np.linalg.eigh(K)
designs={}
for power,ridge in [(1,.05),(2,.1),(3,.2),(4,.3)]:
    KK=(U*d**power)@U.T;KK/=np.trace(KK)/12
    C=KK[np.ix_(bad,good)]@np.linalg.inv(KK[np.ix_(good,good)]+ridge*np.eye(9))
    pred=C@A[good]
    designs[f"power{power}_ridge{ridge}"]=(C,pred)
rank=np.load("/work/rank_completion.npz")
C=rank["coefficients"][0]
pred=C@A[good]
# Match the median healthy smoothed-weight energy, rather than the much larger exact extrapolation.
sg=np.stack([gaussian_filter(a.reshape(28,28),2).ravel() for a in A[good]])
sp=np.stack([gaussian_filter(a.reshape(28,28),2).ravel() for a in pred])
scale=np.median(np.linalg.norm(sg,axis=1))/np.linalg.norm(sp,axis=1)
designs["bounded_rank9"]=(scale[:,None]*C,scale[:,None]*pred)
np.set_printoptions(precision=3,suppress=True,linewidth=150)
for name,(C,P) in designs.items():
    print("\nDESIGN",name,"norms",np.linalg.norm(P,axis=1),"sums",P.sum(1),"coefficients:\n",C)
    for j,p in zip(bad,P):
        print("unit",j,"\n",p.reshape(7,4,7,4).mean((1,3)))
np.savez("/work/bounded_designs.npz",names=np.array(list(designs)),
         coefficients=np.stack([r[0] for r in designs.values()]),
         rows=np.stack([r[1] for r in designs.values()]))
