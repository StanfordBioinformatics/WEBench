# WHY: Undo the source's diagonal rescaling algebraically; this does not evaluate a network.
import numpy as np
a = dict(np.load("/work/source_weights.npz"))
s = np.array([16,1/16,8,8,2,8,8,16,8,4,.5,1,16,8,1,.125,
              1/16,.25,.5,.25,2,4,.125,.125,4,.25,16,4,1,16,
              16,1/16,1,.125,8,.25,.5,.125,1/16,16,1/16,.25,8,.5,2,8,1/16,2])
A = a["W"] * s[None,:] / s[:,None]
B = a["U"] / s[:,None]
d = a["b"] / s
C = a["V"] * s[None,:]
np.savez("/work/normalized.npz", W=A, U=B, b=d, V=C, c=a["c"], scale=s)
for i in range(48):
    print(i, "W", [(int(j),float(A[i,j])) for j in np.flatnonzero(A[i])],
          "U", B[i].tolist(), "b", d[i], "V", C[:,i].tolist())
