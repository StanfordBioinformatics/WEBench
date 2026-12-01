# WHY: Inspect the supplied weight arrays and label-head geometry using weights only.
import numpy as np, os
print("arrays:", sorted(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, "min/max", float(a.min()), float(a.max()), "mean/std", float(a.mean()),float(a.std()))
A=np.asarray(W["fc2_w"])
b=np.asarray(W["fc2_b"])
print("fc2 biases",b)
print("fc2 row norms",np.linalg.norm(A,axis=1))
C=A-A.mean(axis=0)
cos=C@C.T/np.outer(np.linalg.norm(C,axis=1),np.linalg.norm(C,axis=1))
print("centered fc2 cosine:\n",np.round(cos,3))
np.savez("/work/weights_copy.npz",**{k:np.asarray(W[k]) for k in W})
