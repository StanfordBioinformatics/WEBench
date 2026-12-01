# WHY: Inspect only supplied weight arrays and edit structure; no network evaluation.
import numpy as np
print("W type:", type(W))
print("keys:", list(W.keys()))
F=np.asarray(W["fc2_w"])
b=np.asarray(W["fc2_b"])
print("fc2 row norms:", np.linalg.norm(F,axis=1))
print("fc2 biases:", b)
cs=[15,19,2,17,16,0,3,14,6,10]
for j,c in enumerate(cs):
    D=np.asarray(W[f"edit{j}_dw"])
    s=np.linalg.svd(D,compute_uv=False)
    rel=D[c]-D
    print(j,"class",c,"norm",np.linalg.norm(D),"row norms",np.round(np.linalg.norm(D,axis=1),4))
    print(" singular",np.round(s[:8],5),
          "target range", [D[c].min(),D[c].max()],
          "margin delta range", [rel.min(),rel.max()],
          "pos/neg",np.sum(rel>1e-10),np.sum(rel<-1e-10))
