# WHY: Inspect output-weight edits and their target-versus-competitor signs without running a network.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
print("W type:", type(W))
print("keys:", list(W.keys()))
F=np.asarray(W["fc2_w"]); b=np.asarray(W["fc2_b"])
targets=[16,19,14,17,15,12,0,2,11,13]
print("fc2 row norms:", np.round(np.linalg.norm(F,axis=1),4))
print("fc2 biases:", np.round(b,4))
print("fc1 bias range:", np.min(W["fc1_b"]),np.max(W["fc1_b"]))
for j,c in enumerate(targets):
    D=np.asarray(W[f"edit{j}_dw"])
    A=D[c]-np.delete(D,c,axis=0)
    s=np.linalg.svd(D,compute_uv=False)
    print("\nedit",j,"target",c,"norm",np.linalg.norm(D),"singular",np.round(s[:6],6))
    print("row norms",np.round(np.linalg.norm(D,axis=1),5))
    print("target min/max/mean:",D[c].min(),D[c].max(),D[c].mean(),
          "relative min/max/mean:",A.min(),A.max(),A.mean(),
          "positive fraction:",np.mean(A>0))
    print("alignment with F:",np.sum(D*F)/(np.linalg.norm(D)*np.linalg.norm(F)))
np.savez("/work/weights_copy.npz",**{k:np.asarray(v) for k,v in W.items()})
