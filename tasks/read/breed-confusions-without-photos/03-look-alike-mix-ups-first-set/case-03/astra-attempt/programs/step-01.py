# WHY: Inspect the supplied weights and compare output rows; these are weight-only calculations.
import numpy as np
print(type(W))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, "min/max", float(a.min()), float(a.max()),
          "mean/std", float(a.mean()), float(a.std()))
A=np.asarray(W["fc2_w"])
b=np.asarray(W["fc2_b"])
C=A@A.T/np.sqrt(np.outer((A*A).sum(1),(A*A).sum(1)))
np.set_printoptions(precision=4,suppress=True,linewidth=160)
print("fc2 bias",b)
print("fc2 norms",np.linalg.norm(A,axis=1))
print("fc2 cosine",C)
print("fc1 singular values", np.linalg.svd(W["fc1_w"],compute_uv=False))
