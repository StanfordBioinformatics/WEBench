# WHY: Inspect output-weight edits, row support, and weight-only alignments for possible monotonic effects.
import numpy as np
from pathlib import Path
print("keys", list(W.keys()))
F = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
cs = [14,15,19,10,4,6,3,12,1,17]
print("fc2 norms", np.linalg.norm(F,axis=1))
print("fc2 biases", b)
print("fc1 bias", np.min(W["fc1_b"]), np.max(W["fc1_b"]))
for j,c in enumerate(cs):
    D = np.asarray(W[f"edit{j}_dw"])
    rn = np.linalg.norm(D,axis=1)
    R = D[c] - np.mean(np.delete(D,c,axis=0),axis=0)
    print("\nedit",j,"breed",c,"norm",np.linalg.norm(D),"row norms",rn)
    print("target-relative min/max/mean",R.min(),R.max(),R.mean(),"positive",np.sum(R>0),
          "alignment fc2c",R@F[c]/(np.linalg.norm(R)*np.linalg.norm(F[c])))
    print("SVD",np.linalg.svd(D,compute_uv=False)[:6])
np.savez("/work/weights.npz", **{k:np.asarray(v) for k,v in W.items()})
