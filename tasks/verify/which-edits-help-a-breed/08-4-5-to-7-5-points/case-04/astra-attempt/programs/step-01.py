# WHY: Inspect supplied weight arrays and edit structure without evaluating the network.
import numpy as np
print("Weight keys:", list(W.keys()))
classes = [1,12,19,16,3,6,7,14,5,13]
V = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
print("fc2 weight range/norm:", V.min(), V.max(), np.linalg.norm(V))
print("fc2 biases:", b)
for j,c in enumerate(classes):
    D = np.asarray(W[f"edit{j}_dw"])
    M = D[c] - np.delete(D,c,axis=0)
    s = np.linalg.svd(D, compute_uv=False)
    print(j, "target", c, "norm", np.linalg.norm(D),
          "nonzero rows", np.flatnonzero(np.any(D != 0,axis=1)),
          "range", (D.min(),D.max()),
          "margin range", (M.min(),M.max()),
          "margin sign fractions", (np.mean(M>0),np.mean(M<0)),
          "singular values", s[:6])
np.savez("/work/weights_copy.npz", **{k:np.asarray(v) for k,v in W.items()})
