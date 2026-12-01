# WHY: Inspect supplied weights and output-head geometry without running the network.
import numpy as np
print("W type:", type(W))
print("keys:", list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, "range", (float(a.min()),float(a.max())), "mean/std", (float(a.mean()),float(a.std())))
A=np.asarray(W["fc2_w"])
print("fc2 bias:", W["fc2_b"])
print("fc2 row norms:", np.linalg.norm(A,axis=1))
print("fc2 cosine:\n",np.round(A@A.T/np.outer(np.linalg.norm(A,axis=1),np.linalg.norm(A,axis=1)),3))
np.savez("/work/weights.npz", **{k:np.asarray(W[k]) for k in W})
