# WHY: Inspect the supplied weight tensors and their sparse structure; this does not execute a network.
import numpy as np
print(type(W))
print(W.keys() if hasattr(W, "keys") else "")
for name in ["W", "U", "b", "V", "c"]:
    a = np.asarray(W[name])
    print(name, a.shape, "nonzero", np.count_nonzero(a))
np.savez("/work/source_weights.npz", **{name: W[name] for name in ["W","U","b","V","c"]})
A=np.asarray(W["W"]); U=np.asarray(W["U"]); b=np.asarray(W["b"]); V=np.asarray(W["V"])
for i in range(48):
    print(i, "b",b[i], "U",U[i].tolist(), "rec", [(int(j),float(A[i,j])) for j in np.flatnonzero(A[i])], "V",V[:,i].tolist())
print("c",W["c"])
