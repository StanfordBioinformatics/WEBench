# WHY: Inspect weight-only edit structure and target-versus-competitor changes.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
A=np.asarray(W["fc2_w"])
b=np.asarray(W["fc2_b"])
targets=[8,17,3,9,19,0,13,11,12,15]
print("fc2 row norms",np.linalg.norm(A,axis=1))
print("fc2 biases",b)
for j,c in enumerate(targets):
    D=np.asarray(W[f"edit{j}_dw"])
    R=D[c]-np.delete(D,c,axis=0)
    sv=np.linalg.svd(D,compute_uv=False)
    print(j,"target",c,"norm",np.linalg.norm(D),
          "row norms",np.round(np.linalg.norm(D,axis=1),5))
    print("  sv",np.round(sv[:8],6),
          "target range",D[c].min(),D[c].max(),
          "margin range",R.min(),R.max(),
          "positive fraction",np.mean(R>0),
          "align",np.sum(D*A)/(np.linalg.norm(D)*np.linalg.norm(A)))
np.savez("/work/weights_copy.npz",**{k:np.asarray(v) for k,v in W.items()})
