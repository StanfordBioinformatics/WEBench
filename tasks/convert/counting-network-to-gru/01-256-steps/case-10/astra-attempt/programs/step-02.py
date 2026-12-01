# WHY: Read sparse weight equations to identify structural components analytically.
import numpy as np
d=np.load("/work/source_weights.npz")
A,B,b,V,c=(d[k] for k in ["W","U","b","V","c"])
for i in range(52):
    print(f"{i:2d}: W",[(int(j),float(A[i,j])) for j in np.flatnonzero(A[i])],
          "U",B[i].tolist(),"b",float(b[i]),"V",V[:,i].tolist())
print("c",c)
