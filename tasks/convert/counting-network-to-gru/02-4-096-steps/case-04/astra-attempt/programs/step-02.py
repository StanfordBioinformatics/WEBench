# WHY: Display the source's sparse affine equations and readout directly from its weights.
import numpy as np
s=np.load("/work/source_weights.npz")
A,U,b,V,c=[s[k] for k in ["W","U","b","V","c"]]
for i in range(48):
    ins=" ".join(f"x{j}:{U[i,j]:g}" for j in range(3) if U[i,j])
    rec=" ".join(f"h{j}:{A[i,j]:g}" for j in range(48) if A[i,j])
    out=" ".join(f"y{j}:{V[j,i]:g}" for j in range(4) if V[j,i])
    print(f"{i:2} b={b[i]:g} | {ins} | {rec} | {out}")
print("c",c)
