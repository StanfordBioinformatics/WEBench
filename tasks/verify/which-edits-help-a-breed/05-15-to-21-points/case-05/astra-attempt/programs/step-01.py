# WHY: Inspect weight-only edit structure and whether target-class margins change monotonically for nonnegative head features.
import numpy as np
print("W type:", type(W))
print("Names:", list(W.keys()))
F = np.asarray(W["fc2_w"])
targets = [16,19,14,17,15,12,0,2,11,13]
np.set_printoptions(precision=5, suppress=True, linewidth=180)
print("fc2 row norms:", np.linalg.norm(F,axis=1))
print("fc2 biases:", W["fc2_b"])
for j,c in enumerate(targets):
    D = np.asarray(W[f"edit{j}_dw"])
    M = D[c][None,:]-np.delete(D,c,axis=0)
    s = np.linalg.svd(D,compute_uv=False)
    print("\nEDIT",j,"TARGET",c)
    print("row norms:",np.linalg.norm(D,axis=1))
    print("singular values:",s[:8])
    print("target row: min/max/mean, positive fraction:",D[c].min(),D[c].max(),D[c].mean(),np.mean(D[c]>0))
    print("margin changes: min/max/mean, positive fraction:",M.min(),M.max(),M.mean(),np.mean(M>0))
    print("alignment with fc2:",np.sum(D*F), "target alignment:",D[c]@F[c])
