# WHY: Inspect the supplied arrays and compare classifier weight rows without running the network.
import numpy as np
from scipy.spatial.distance import squareform, pdist
print("Arrays:", [(k, v.shape) for k,v in W.items()])
print("Known:", W["known_units"])
A = np.asarray(W["fc2_w"], dtype=float)
b = np.asarray(W["fc2_b"], dtype=float)
print("Head bias:", np.round(b,4))
print("Row norm:", np.round(np.linalg.norm(A,axis=1),4))
C = A @ A.T / np.outer(np.linalg.norm(A,axis=1),np.linalg.norm(A,axis=1))
print("Head cosine:\n", np.round(C,3))
for k in W:
    a=np.asarray(W[k])
    if k not in ("known_units","names_onehot"):
        print(k, "range", round(float(a.min()),4),round(float(a.max()),4),
              "mean/std",round(float(a.mean()),5),round(float(a.std()),5))
np.savez("/work/weights_copy.npz", **{k:np.asarray(v) for k,v in W.items()})
