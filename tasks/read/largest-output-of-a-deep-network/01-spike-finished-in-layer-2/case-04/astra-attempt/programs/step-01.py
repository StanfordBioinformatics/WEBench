# WHY: Inspect only the supplied weights and biases to identify structure for exact analysis.
import numpy as np
for k in range(1,8):
    A=np.asarray(W[f"W{k}"])
    b=np.asarray(W[f"b{k}"])
    print("layer", k, "shape", A.shape, "nonzeros", np.count_nonzero(A),
          "range", (A.min(),A.max()), "rank", np.linalg.matrix_rank(A))
    print(" row nonzero counts:", np.unique(np.count_nonzero(A,axis=1),return_counts=True))
    print(" bias:", b)
    u=np.unique(A)
    print(" weight values:", u if len(u)<70 else
          {"count":len(u),"first":u[:12],"last":u[-12:]})
np.savez("/work/source_weights.npz", **{key:np.array(value) for key,value in W.items()})
