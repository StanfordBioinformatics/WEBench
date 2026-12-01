# WHY: Inspect the supplied arrays and compare output-unit weight vectors; no network is evaluated.
import numpy as np
from scipy.spatial.distance import cdist
print(type(W))
for k in W:
    a=np.asarray(W[k])
    print(k,a.shape, "range",float(a.min()),float(a.max()),"norm",float(np.linalg.norm(a)))
F=np.asarray(W["fc2_w"])
K=np.asarray(W["known_units"])
print("known_units:",K)
print("fc2 biases:",W["fc2_b"])
print("row norms:",np.linalg.norm(F,axis=1))
cos=F@F.T/np.outer(np.linalg.norm(F,axis=1),np.linalg.norm(F,axis=1))
print("fc2 row cosine:\n",np.round(cos,3))
np.savez("/work/weights.npz", **{k:np.asarray(W[k]) for k in W})
