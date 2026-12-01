# WHY: Inspect the supplied arrays and compare output-weight directions with the named anchors.
import numpy as np
from scipy.spatial.distance import cdist
print("Arrays:", [(k, v.shape) for k,v in W.items()])
known=np.asarray(W["known_units"],dtype=int)
A=np.asarray(W["fc2_w"])
B=np.asarray(W["fc1_w"])
def cos(X):
    return X@X.T / np.maximum(np.linalg.norm(X,axis=1)[:,None]*np.linalg.norm(X,axis=1)[None,:],1e-30)
np.set_printoptions(precision=3,suppress=True,linewidth=180)
print("Known:",known)
print("fc2 biases:",W["fc2_b"])
print("fc2 norms:",np.linalg.norm(A,axis=1))
print("fc2 cosine:\n",cos(A))
print("fc2 @ fc1 cosine:\n",cos(A@B))
print("fc2 centered cosine:\n",cos(A-A.mean(axis=0)))
print("Layer statistics:")
for k,v in W.items():
    if k not in ("names_onehot","known_units"):
        print(k, "min/max/mean/std",np.min(v),np.max(v),np.mean(v),np.std(v))
