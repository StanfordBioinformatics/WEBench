# WHY: Inspect the supplied metadata and class-weight geometry without running the network.
import numpy as np, os
print(type(W))
print(list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k,a.shape, "range", (float(a.min()),float(a.max())), "mean/std", (float(a.mean()),float(a.std())))
F=np.array(W['fc2_w'])
K=np.array(W['known_units'],dtype=int)
C=F@F.T/np.sqrt(np.outer(np.sum(F*F,1),np.sum(F*F,1)))
print("known",K)
print("fc2 cosine:\n",np.round(C,3))
print("fc2 bias",W['fc2_b'])
np.savez('/work/weights.npz',**{k:np.asarray(v) for k,v in W.items()})
