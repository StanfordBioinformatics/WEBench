# WHY: Inspect the supplied weight arrays and their sparse algebraic structure.
import numpy as np
print(type(W))
print(W.keys() if hasattr(W, "keys") else "")
for k in ["W","U","b","V","c"]:
    a = np.asarray(W[k])
    print(k, a.shape, "nonzero", np.count_nonzero(a))
np.savez("/work/source_weights.npz", **{k: np.asarray(W[k]) for k in ["W","U","b","V","c"]})
A=np.asarray(W["W"]); U=np.asarray(W["U"]); b=np.asarray(W["b"]); V=np.asarray(W["V"])
for i in range(48):
    print(i, "rec", [(int(j),float(A[i,j])) for j in np.flatnonzero(A[i])],
          "in", U[i].tolist(), "bias", b[i], "out", V[:,i].tolist())
print("c", W["c"])
