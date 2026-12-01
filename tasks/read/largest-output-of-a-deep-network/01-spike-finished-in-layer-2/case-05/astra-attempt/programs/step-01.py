# WHY: Inspect the supplied weight arrays and their structure without evaluating the network.
import numpy as np
print(type(W))
print(list(W.keys()))
for k in range(1,8):
    A, b = W[f"W{k}"], W[f"b{k}"]
    print(k, A.shape, "nonzero", np.count_nonzero(A),
          "range", (A.min(), A.max()), "rank", np.linalg.matrix_rank(A),
          "bias range", (b.min(), b.max()))
    print("bias:", b)
    if k == 7:
        print("output weights:", A)
np.savez("/work/source_weights.npz", **{n: W[n] for n in W.keys()})
