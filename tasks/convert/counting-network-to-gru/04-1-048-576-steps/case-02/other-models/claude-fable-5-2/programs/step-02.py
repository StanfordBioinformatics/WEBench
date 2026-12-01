# WHY: Print the nonzero structure of the source weights to identify units, scales and wiring; weights-only analysis.
import numpy as np
np.set_printoptions(linewidth=250, precision=6, suppress=True)
Wm, U, b, V, c = W['W'], W['U'], W['b'], W['V'], W['c']
print(Wm.shape, U.shape, b.shape, V.shape, c.shape)
print("nnz W", np.count_nonzero(Wm), "nnz U", np.count_nonzero(U), "nnz b", np.count_nonzero(b), "nnz V", np.count_nonzero(V))
print("c", c)
for i in range(52):
    nz = np.nonzero(Wm[i])[0]
    print(f"unit {i:2d}: b={b[i]:.6g} U={U[i]} W: " + ", ".join(f"{j}:{Wm[i,j]:.6g}" for j in nz))
print()
for j in range(4):
    nz = np.nonzero(V[j])[0]
    print(f"out {j}: c={c[j]:.6g} V: " + ", ".join(f"{k}:{V[j,k]:.6g}" for k in nz))
