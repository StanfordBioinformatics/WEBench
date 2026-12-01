# WHY: Inspect supplied weights and edit structure without running a network.
import numpy as np
print("W type:", type(W))
print("keys:", list(W.keys()))
targets = [8,17,3,15,19,14,18,1,16,2]
for name in ["fc1_w","fc1_b","fc2_w","fc2_b"]:
    a = np.asarray(W[name])
    print(name, a.shape, "min/max", a.min(), a.max(), "norm", np.linalg.norm(a))
for j,c in enumerate(targets):
    d = np.asarray(W[f"edit{j}_dw"])
    sv = np.linalg.svd(d, compute_uv=False)
    margins = d[c] - np.delete(d,c,axis=0)
    print("\nEDIT",j,"target",c,"norm",np.linalg.norm(d))
    print("row norms",np.round(np.linalg.norm(d,axis=1),5))
    print("singular values",np.round(sv,6))
    print("target min/max/mean",d[c].min(),d[c].max(),d[c].mean(),
          "margin min/max",margins.min(),margins.max(),
          "positive fraction",np.mean(margins>0))
