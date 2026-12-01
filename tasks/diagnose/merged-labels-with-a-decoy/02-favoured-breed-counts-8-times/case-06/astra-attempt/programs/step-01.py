# WHY: Inspect supplied weight statistics only; no network inputs or activations are computed.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
print("W type:", type(W))
print("arrays:", list(W.keys()))
V=np.array(W["fc2_w"]); b=np.array(W["fc2_b"])
F=np.array(W["fc1_w"]); d=np.array(W["fc1_b"])
np.set_printoptions(precision=5, suppress=True, linewidth=180)
print("fc2: class, bias, mean, std, norm, positive_fraction, median")
for i in range(12):
    print(i, b[i], V[i].mean(), V[i].std(), np.linalg.norm(V[i]), (V[i]>0).mean(), np.median(V[i]))
print("fc2 cosine:\n", V@V.T / np.outer(np.linalg.norm(V,axis=1),np.linalg.norm(V,axis=1)))
print("fc1 row/column mean ranges:", F.mean(1).min(), F.mean(1).max(), F.mean(0).min(),F.mean(0).max())
print("fc1 bias:",d)
print("fc2 sum rows:",V.sum(axis=0))
print("All tensor stats")
for k in W:
    x=np.array(W[k])
    print(k, x.shape, "min/max/mean/std/norm",x.min(),x.max(),x.mean(),x.std(),np.linalg.norm(x))
np.savez("/work/weights.npz",**{k:np.array(W[k]) for k in W})
