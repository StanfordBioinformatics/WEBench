# WHY: Inspect only the supplied weights and available optimization tools; no network evaluation.
import numpy as np
import scipy
from scipy.optimize import milp
print("W type:", type(W))
print("Keys:", list(W.keys()))
for k in range(1, 8):
    a, b = W[f"W{k}"], W[f"b{k}"]
    print(k, "shape", a.shape, "nnz", np.count_nonzero(a),
          "range", (a.min(), a.max()), "bias range", (b.min(), b.max()),
          "unique weights", len(np.unique(a)))
    print("row nnz:", np.count_nonzero(a, axis=1))
print("SciPy:", scipy.__version__)
np.savez("/work/source_weights.npz", **W)
