# WHY: Read weight coefficients only, to recover the hand-built network equations.
import numpy as np
s=np.load("/work/source.npz")
A,U,b,V,c=[s[k] for k in ["W","U","b","V","c"]]
for i in range(40):
    print(f"{i:2d}: b={b[i]:g} U={U[i].tolist()} W="+
          str([(int(j),float(A[i,j])) for j in np.flatnonzero(A[i])])+
          " V="+str(V[:,i].tolist()))
print("c",c)
