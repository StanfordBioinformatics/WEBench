# WHY: Inspect supplied weight tensors and edit structure using weights only.
import numpy as np
print(type(W))
print(list(W.keys()))
V = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
print("fc2 weight range/norm:", V.min(), V.max(), np.linalg.norm(V))
print("fc2 biases:", b)
targets = [15,19,2,17,16,0,3,14,6,10]
for j,c in enumerate(targets):
    D = np.asarray(W[f"edit{j}_dw"])
    s = np.linalg.svd(D, compute_uv=False)
    margin = D[c] - np.delete(D,c,axis=0)
    print("\nedit",j,"target",c,
          "norm",np.linalg.norm(D),
          "row norms",np.round(np.linalg.norm(D,axis=1),4))
    print("singular values:",np.round(s,5))
    print("target row: min/max/mean", D[c].min(),D[c].max(),D[c].mean(),
          "margin min/max",margin.min(),margin.max(),
          "margin nonnegative fraction",np.mean(margin>=0))
