# WHY: Inspect supplied constants and conditioning of the first-layer variance equations.
import numpy as np
for k in W:
    a=W[k]
    print(k, a.shape, np.min(a), np.max(a), np.linalg.norm(a))
print("be1",W["be1"])
print("g1",W["g1"])
A=W["W1"]
p,q=np.tril_indices(A.shape[1])
T=A[:,p]*A[:,q]*np.where(p==q,1,2)
print("spectrum row outer product equations",np.linalg.svd(T,compute_uv=False))
