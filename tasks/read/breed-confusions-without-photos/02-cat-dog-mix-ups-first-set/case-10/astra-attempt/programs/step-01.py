# WHY: Inspect the supplied weights and class-head relationships without evaluating any input.
import numpy as np
print(type(W))
print(list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, "min/max",float(a.min()),float(a.max()),"mean/std",float(a.mean()),float(a.std()),"norm",float(np.linalg.norm(a)))
A=np.asarray(W["fc2_w"])
b=np.asarray(W["fc2_b"])
print("fc2 biases",b)
print("fc2 Gram:\n",np.round(A@A.T,4))
Ac=A-A.mean(axis=0)
print("centered cosine:\n",np.round((Ac@Ac.T)/np.outer(np.linalg.norm(Ac,axis=1),np.linalg.norm(Ac,axis=1)),3))
print("head singular values",np.linalg.svd(Ac,compute_uv=False))
np.savez("/work/weights.npz",**{k:np.asarray(W[k]) for k in W})
