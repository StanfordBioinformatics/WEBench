# WHY: Inspect weight structure and available solvers; no network evaluation is performed.
import numpy as np
import importlib.util
print("W type:", type(W))
print("Keys:", list(W.keys()))
for k in range(1, 8):
    A = W[f"W{k}"]
    b = W[f"b{k}"]
    print(f"Layer {k}: shape={A.shape}, nonzeros={np.count_nonzero(A)}, range=({A.min()},{A.max()})")
    print("  row nonzeros:", np.count_nonzero(A, axis=1))
    print("  biases:", b)
for name in ["scipy", "highspy", "gurobipy", "pyscipopt", "z3"]:
    print(name, bool(importlib.util.find_spec(name)))
