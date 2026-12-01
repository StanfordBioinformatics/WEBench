# WHY: Inspect indexed nonzero coefficients and graph structure; no network execution.
import numpy as np
A = W["W"]
for i in range(20):
    terms = [(int(j), float(A[i,j])) for j in np.flatnonzero(A[i])]
    print(f"h[{i}]': incoming={terms}, bias={W['b'][i]}, initial={W['h0'][i]}")
for j in range(4):
    print(f"y[{j}]:", [(int(i), float(W["V"][j,i])) for i in np.flatnonzero(W["V"][j])],
          "constant", W["c"][j])
np.savez("/work/source_arrays.npz", **{k: np.asarray(v) for k,v in W.items()})
