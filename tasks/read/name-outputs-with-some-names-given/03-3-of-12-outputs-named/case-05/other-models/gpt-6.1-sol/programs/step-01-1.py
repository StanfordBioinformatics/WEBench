# WHY: Inspect supplied tensors and output-head geometry without running the network.
import numpy as np
from scipy.spatial.distance import squareform,pdist
print(type(W))
for k in W:
    a=np.asarray(W[k])
    print(k,a.shape, 'range',float(a.min()),float(a.max()),'mean/std',float(a.mean()),float(a.std()))
print("known", W["known_units"])
A=np.asarray(W["fc2_w"])
B=A-A.mean(0)
C=B/np.linalg.norm(B,axis=1,keepdims=True)
print("head row norms", np.round(np.linalg.norm(A,axis=1),3))
print("head biases",W["fc2_b"])
print("centered head cosine\n",np.round(C@C.T,2))
np.savez('/work/weights.npz',**{k:np.asarray(W[k]) for k in W})
