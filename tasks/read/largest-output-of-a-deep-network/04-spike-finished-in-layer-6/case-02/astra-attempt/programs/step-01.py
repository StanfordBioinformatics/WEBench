# WHY: Inspect weight structure and solver availability; no input is evaluated.
import numpy as np
import scipy
print("W type:", type(W))
print("keys:", list(W.keys()))
for k in range(1, 8):
    A = W[f"W{k}"]
    b = W[f"b{k}"]
    print(f"Layer {k}: shape={A.shape}, nnz={np.count_nonzero(A)}, "
          f"range=[{A.min()}, {A.max()}], bias range=[{b.min()}, {b.max()}]")
    print(" row nnz:", np.count_nonzero(A, axis=1))
    print(" bias:", b)
print("scipy", scipy.__version__)
from scipy.optimize import milp
print("scipy MILP available")
np.savez("/work/source_weights.npz", **W)
