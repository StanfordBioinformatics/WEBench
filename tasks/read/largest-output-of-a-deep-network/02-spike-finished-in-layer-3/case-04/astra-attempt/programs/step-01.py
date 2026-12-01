# WHY: Inspect supplied weight arrays only; no network is evaluated at an input.
import numpy as np
print(type(W))
print(list(W.keys()))
for k in range(1, 8):
    A=np.asarray(W[f"W{k}"])
    b=np.asarray(W[f"b{k}"])
    print(f"Layer {k}: shape={A.shape}, nonzeros={np.count_nonzero(A)}, "
          f"range=[{A.min()}, {A.max()}], bias=[{b.min()}, {b.max()}]")
    print("row nonzeros:", np.count_nonzero(A,axis=1))
    vals,cnts=np.unique(A,return_counts=True)
    print("unique weights:",len(vals),list(zip(vals,cnts))[:35])
print("b7:", W["b7"])
