# WHY: Inspect the supplied weights without evaluating the network at any input.
import numpy as np
print(type(W))
print(list(W.keys()))
for k in range(1,8):
    a=np.asarray(W[f"W{k}"])
    b=np.asarray(W[f"b{k}"])
    print(f"Layer {k}: shape={a.shape}, nonzeros={np.count_nonzero(a)}, range=({a.min()}, {a.max()})")
    print("  row nonzeros:", np.count_nonzero(a,axis=1))
    print("  bias:", b)
    vals=np.unique(a)
    print("  weight values:", vals if len(vals)<100 else f"{len(vals)} unique: {vals[:15]} ... {vals[-15:]}")
