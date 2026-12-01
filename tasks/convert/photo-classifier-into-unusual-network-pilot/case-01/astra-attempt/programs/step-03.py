# WHY: Analyze only the second-layer filters and classifier coefficients for redundancy.
import numpy as np
S = np.load("/work/source_weights.npz")
B=S["w2"].reshape(12,-1)
d=S["head"][:,1]-S["head"][:,0]
print("conv2 cosine:\n",np.round((B@B.T)/np.outer(np.linalg.norm(B,axis=1),np.linalg.norm(B,axis=1)),2))
print("conv2 singular values",np.linalg.svd(B,compute_uv=False))
print("weighted singular values",np.linalg.svd(d[:,None]*B,compute_uv=False))
print("signed DC-weighted classifier first channels",d@S["w2"].sum((2,3)))
# Singular values after average-pooling is folded into source conv2.
from scipy.signal import convolve2d
P=np.empty((12,8,4,4))
for o in range(12):
    for c in range(8):
        P[o,c]=convolve2d(S["w2"][o,c],np.ones((2,2))/4)
print("pool-folded cosine:\n",np.round((P.reshape(12,-1)@P.reshape(12,-1).T)/np.outer(np.linalg.norm(P.reshape(12,-1),axis=1),np.linalg.norm(P.reshape(12,-1),axis=1)),2))
print("poolfold norms",np.linalg.norm(P.reshape(12,-1),axis=1))
print("source DC per-layer weights \n",np.round(S["w1"].sum((2,3)),4))
