# WHY: Inspect the supplied weight arrays and their sparsity to identify the source's analytic mechanism.
import numpy as np
print("Container type:", type(W))
print("Keys:", list(W.keys()))
for name in ["width_budget", "rate", "check_steps", "b", "c", "h0", "V"]:
    print(name, np.asarray(W[name]))
A = np.asarray(W["W"])
for i in range(A.shape[0]):
    print("row", i, "bias", W["b"][i],
          "incoming", [(int(j), float(A[i,j])) for j in np.flatnonzero(A[i])])
np.savez("/work/source_arrays.npz", **{k: np.asarray(W[k]) for k in W.keys()})
