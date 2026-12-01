# WHY: Inspect the supplied weights and available solvers without evaluating the network.
import numpy as np, importlib.util
print(type(W))
for k in range(1,8):
    A=np.asarray(W[f"W{k}"]); b=np.asarray(W[f"b{k}"])
    print(f"layer {k}: shape={A.shape}, nonzero={np.count_nonzero(A)}, range=({A.min()}, {A.max()}), bias range=({b.min()}, {b.max()})")
    print("  row nonzeros:", np.count_nonzero(A,axis=1))
    print("  biases:", b)
print("solver modules:", {m:importlib.util.find_spec(m) is not None for m in ["scipy","highspy","pyscipopt","gurobipy","z3"]})
np.savez("/work/source_weights.npz", **{k:np.array(v) for k,v in W.items()})
