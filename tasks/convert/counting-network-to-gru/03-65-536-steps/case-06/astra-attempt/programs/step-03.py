# WHY: Undo the power-of-two scaling and inspect equivalent symbolic recurrences.
import numpy as np
D = np.load("/work/source_weights.npz")
s = np.array([.5,.0625,4,8,.5,1,2,.25,4,1,8,1,.0625,.5,.25,4,.5,8,16,1,.5,.25,16,16,8,8,1,2,8,16,4,8,.125,4,.125,4,.125,2,8,4,8], dtype=np.float64)
A = D["W"] * s[None,:] / s[:,None]
B = D["U"] / s[:,None]
b = D["b"] / s
C = D["V"] * s[None,:]
for i in range(42):
    print(i, "W", [(int(j),float(A[i,j])) for j in np.flatnonzero(A[i])],
          "U", B[i].tolist(), "b", b[i], "V", C[:,i].tolist())
np.savez("/work/canonical.npz", W=A, U=B, b=b, V=C, c=D["c"], scales=s)
