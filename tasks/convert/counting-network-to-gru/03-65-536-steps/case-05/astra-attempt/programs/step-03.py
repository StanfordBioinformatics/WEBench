# WHY: Display every affine state equation and output coefficient from the weights.
import numpy as np
a=np.load("/work/source_weights.npz")
W,U,b,V,c=(a[k] for k in ("W","U","b","V","c"))
for i in range(52):
    terms=" ".join(f"{W[i,j]:g}*h{j}" for j in np.flatnonzero(W[i]))
    print(f"{i:2}: b={b[i]:g} U={U[i]} | {terms} | V={V[:,i]}")
print("c",c)
