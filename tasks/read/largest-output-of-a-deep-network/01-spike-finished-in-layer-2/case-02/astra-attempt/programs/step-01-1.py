# WHY: Inspect the supplied weights for sparsity and algebraic structure; no network inputs are evaluated.
import numpy as np
print(type(W))
print(list(W.keys()))
for k in range(1,8):
    A=np.asarray(W[f"W{k}"]); b=np.asarray(W[f"b{k}"])
    print(f"layer {k}: shape={A.shape}, nonzeros={np.count_nonzero(A)}, range=({A.min()},{A.max()})")
    print("row nnz:",np.count_nonzero(A,axis=1).tolist())
    print("bias:",b.tolist())
print("W7:",np.asarray(W["W7"]).tolist())
np.savez("/work/source_weights.npz",**{k:np.asarray(v) for k,v in W.items()})
