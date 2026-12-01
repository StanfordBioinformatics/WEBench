# WHY: Display weight-defined equations to identify the hand-built mechanisms.
import numpy as np
d = np.load("/work/source_weights.npz")
W,U,b,V,c = [d[k] for k in ("W","U","b","V","c")]
for i in range(52):
    wr = " ".join(f"{j}:{W[i,j]:g}" for j in np.flatnonzero(W[i]))
    ur = " ".join(f"x{j}:{U[i,j]:g}" for j in np.flatnonzero(U[i]))
    vr = " ".join(f"y{j}:{V[j,i]:g}" for j in np.flatnonzero(V[:,i]))
    print(f"{i:2}: W[{wr}] U[{ur}] b={b[i]:g}; V[{vr}]")
print("c:",c)
