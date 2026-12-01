# WHY: Inspect supplied weight tensors and class-row geometry to guide an analytic output-layer edit.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
print("keys:", list(W.keys()))
A = np.asarray(W["fc2_w"], dtype=np.float64)
b = np.asarray(W["fc2_b"], dtype=np.float64)
R = np.asarray(W["redirect"], dtype=int)
np.set_printoptions(precision=4, suppress=True, linewidth=160)
print("redirect:\n", R)
print("fc2 bias:", b)
print("fc2 row norms:", np.linalg.norm(A,axis=1))
print("fc2 mean row norm:",np.linalg.norm(A.mean(axis=0)))
C = A-A.mean(axis=0)
N = C/np.linalg.norm(C,axis=1,keepdims=True)
print("centered cosine matrix:\n", N@N.T)
print("paired cosines:",[(int(s),int(t),float(N[s]@N[t])) for s,t in R])
for key in ["fc1_w","fc1_b","attn_q"]:
    x=np.asarray(W[key])
    print(key, x.shape, "range",x.min(),x.max(),"mean/std",x.mean(),x.std())
print("fc1 row norms:", np.linalg.norm(W["fc1_w"],axis=1))
print("fc1 biases:",W["fc1_b"])
print("fc2 singular values:",np.linalg.svd(C,compute_uv=False))
np.savez("/work/weight_snapshot.npz", **{k:np.asarray(W[k]) for k in W.keys()})
