# WHY: Read the exact sparse source equations and output weights; no activations are computed.
import numpy as np
a = np.load("/work/source_weights.npz")
W,U,b,V,c = (a[k] for k in ["W","U","b","V","c"])
for i in range(52):
    rec = " ".join(f"{W[i,j]:+g}h{j}" for j in np.flatnonzero(W[i]))
    inp = " ".join(f"{U[i,j]:+g}x{j}" for j in np.flatnonzero(U[i]))
    print(f"h{i}: {rec} {inp} {b[i]:+g}; V={V[:,i]}")
print("c",c)
