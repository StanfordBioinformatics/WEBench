# WHY: Inspect supplied metadata and class-weight geometry, without evaluating any input.
import numpy as np
print(list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, "range", (float(a.min()),float(a.max())),
          "mean/std", (float(a.mean()),float(a.std())))
F=np.asarray(W['fc2_w'])
C=F@F.T/np.sqrt(np.outer(np.sum(F*F,1),np.sum(F*F,1)))
print("known",W['known_units'])
print("fc2 cosine:\n",np.round(C,3))
print("fc2 bias",W['fc2_b'])
np.savez('/work/weights.npz',**{k:np.asarray(v) for k,v in W.items()})
