# WHY: Inspect the supplied arrays and weight structure to plan recovery of the Gaussian population moments.
import numpy as np
for k in ("W1","b1","m1","v1","g1","be1","W2","b2","m2","v2","g2","be2","rank","gate"):
    a=W[k]
    print(k,a.shape,"range",np.min(a),np.max(a))
    if k not in ("W1","W2"):
        print("head",a.ravel()[:16])
print("W1 sing",np.linalg.svd(W["W1"],compute_uv=False))
print("W2 sing",np.linalg.svd(W["W2"],compute_uv=False))
