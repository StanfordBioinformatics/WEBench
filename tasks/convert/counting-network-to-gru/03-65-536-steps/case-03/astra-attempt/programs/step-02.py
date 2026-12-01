# WHY: Display exact sparse weight equations for structural decoding, without evaluating activations.
import numpy as np
a = np.load("/work/source_weights.npz")
W,U,b,V,c = (a[k] for k in ("W","U","b","V","c"))
for i in range(50):
    print(i, "W", [(j,float(W[i,j])) for j in np.flatnonzero(W[i])],
          "U", U[i].tolist(), "b",b[i], "V",V[:,i].tolist())
print("c",c)
