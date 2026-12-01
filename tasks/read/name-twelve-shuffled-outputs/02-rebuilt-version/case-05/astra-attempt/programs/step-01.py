# WHY: Inspect the supplied tensors and compare output-head weights without running the network.
import numpy as np
from scipy.spatial.distance import pdist, squareform
print(type(W))
print(list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k,a.shape,a.dtype,"min/max",float(a.min()),float(a.max()),"mean/std",float(a.mean()),float(a.std()))
F=np.asarray(W["fc2_w"])
C=F-F.mean(axis=0)
C=C/np.linalg.norm(C,axis=1,keepdims=True)
print("Head cosine similarities:\n",np.round(C@C.T,3))
print("fc2_b",W["fc2_b"])
print("names",np.argmax(W["names_onehot"],axis=1))
np.savez("/work/weights_copy.npz",**{k:np.asarray(W[k]) for k in W})
