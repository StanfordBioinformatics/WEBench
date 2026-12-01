# WHY: Inspect only the supplied weights to identify algebraic structure useful for a certificate.
import numpy as np
print(type(W))
print(list(W.keys()))
for name in W:
    a = W[name]
    nz = a[a != 0]
    print(name, a.shape, a.dtype, "nonzero", nz.size,
          "range", (float(a.min()), float(a.max())),
          "unique", np.unique(a).size)
print("A first-layer first rows:")
print(np.c_[W["A_W1"][:12], W["A_b1"][:12]])
print("B first-layer first rows:")
print(np.c_[W["B_W1"][:12], W["B_b1"][:12]])
