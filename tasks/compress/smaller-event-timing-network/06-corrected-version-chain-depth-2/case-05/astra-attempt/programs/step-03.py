# WHY: Read nonzero coefficients and output connections to identify exact algebraic mechanisms.
import numpy as np
A, b, V = (np.asarray(W[k]) for k in ("W", "b", "V"))
for i in range(len(b)):
    incoming = [(int(j), float(A[i,j])) for j in np.flatnonzero(A[i])]
    outgoing = [(int(j), float(V[j,i])) for j in np.flatnonzero(V[:,i])]
    print(f"unit {i}: incoming={incoming}, bias={b[i]}, h0={W['h0'][i]}, outputs={outgoing}")
