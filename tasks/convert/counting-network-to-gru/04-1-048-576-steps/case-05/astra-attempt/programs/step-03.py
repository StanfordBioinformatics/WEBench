# WHY: Read the source equations directly from its weights, without running it.
import numpy as np
s=np.load("/work/source_weights.npz")
A,U,b,V,c=[s[k] for k in ("W","U","b","V","c")]
for i in range(52):
    print(f"{i:2d}: b={b[i]:g} U={U[i].tolist()} W=",
          [(int(j),float(A[i,j])) for j in np.flatnonzero(A[i])],
          "V=",V[:,i].tolist())
print("c:",c)
