# WHY: Inspect supplied parameters and head geometry using weights only.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
print("arrays", list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, a.dtype, "min/max", float(a.min()),float(a.max()),
          "mean/std",float(a.mean()),float(a.std()),"norm",float(np.linalg.norm(a)))
F=np.asarray(W["fc1_w"],float); b=np.asarray(W["fc1_b"],float)
C=np.asarray(W["fc2_w"],float); d=C[1]-C[0]
print("edit_spec",W["edit_spec"],"cand_onehot",W["cand_onehot"])
print("fc2_b",W["fc2_b"])
print("fc1 singular values",np.linalg.svd(F,compute_uv=False))
print("fc2 correlation",np.corrcoef(C))
print("head rows: index, difference dog-cat, bias, weight norm")
print(np.column_stack((np.arange(128),d,b,np.linalg.norm(F,axis=1))))
np.savez("/work/source_weights.npz",**{k:np.asarray(W[k]) for k in W})
