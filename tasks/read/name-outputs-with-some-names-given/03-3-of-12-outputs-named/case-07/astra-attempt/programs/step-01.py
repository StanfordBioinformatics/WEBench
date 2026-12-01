# WHY: Inspect the supplied arrays and output-weight similarities without evaluating the network.
import numpy as np
from scipy.spatial.distance import pdist, squareform
print(type(W))
print({k:(v.shape,str(v.dtype)) for k,v in W.items()})
F=np.asarray(W["fc2_w"],dtype=float)
print("known_units",W["known_units"])
print("fc2_b",np.round(W["fc2_b"],4))
print("fc2 row norms",np.round(np.linalg.norm(F,axis=1),4))
C=F@F.T
C=C/np.sqrt(np.outer(np.diag(C),np.diag(C)))
print("fc2 cosine\n",np.round(C,3))
for k in W:
    a=np.asarray(W[k])
    if k not in ("known_units","names_onehot"):
        print(k,"min/mean/max/std",*(round(float(z),5) for z in (a.min(),a.mean(),a.max(),a.std())))
np.savez("/work/weights_copy.npz",**{k:np.asarray(v) for k,v in W.items()})
