# WHY: Read exact coefficients and initial-state constants to identify the hand-built recurrence analytically.
import numpy as np
np.set_printoptions(linewidth=180, precision=17, suppress=True)
A, b, V, c, h0 = (W[k] for k in ("W","b","V","c","h0"))
for i in range(23):
    print(f"unit {i:2d}: bias={b[i]!r}, h0={h0[i]!r}, incoming=",
          [(int(j), float(A[i,j])) for j in np.flatnonzero(A[i])])
for j in range(4):
    print(f"output {j}: c={c[j]!r}, incoming=",
          [(int(i), float(V[j,i])) for i in np.flatnonzero(V[j])])
