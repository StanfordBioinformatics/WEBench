# WHY: Inspect supplied weight arrays and compare classifier rows without running the network.
import numpy as np
from scipy.spatial.distance import pdist, squareform
print(type(W))
print([(k, np.asarray(W[k]).shape) for k in W])
A=np.asarray(W["fc2_w"])
b=np.asarray(W["fc2_b"])
print("known_units", W["known_units"])
print("fc2 norms",np.round(np.linalg.norm(A,axis=1),4))
print("fc2 bias",np.round(b,4))
C=A@A.T/np.outer(np.linalg.norm(A,axis=1),np.linalg.norm(A,axis=1))
print("fc2 cosine\n",np.round(C,3))
print("fc2 Euclidean distance\n",np.round(squareform(pdist(A)),3))
print("conv layer statistics:")
for k in W:
    if k not in ("known_units","names_onehot"):
        v=np.asarray(W[k])
        print(k, "min,max,mean,sd",*[float(t) for t in (v.min(),v.max(),v.mean(),v.std())])
np.savez("/work/weights.npz", **{k: np.asarray(W[k]) for k in W})
