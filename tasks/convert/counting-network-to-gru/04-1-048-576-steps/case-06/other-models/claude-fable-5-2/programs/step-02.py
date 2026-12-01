# WHY: Print the source arrays in a readable sparse form to understand the hand-built structure (weights-only analysis).
import numpy as np
np.set_printoptions(linewidth=250, precision=6, suppress=True)
Wm, U, b, V, c = W['W'], W['U'], W['b'], W['V'], W['c']
print(Wm.shape, U.shape, b.shape, V.shape, c.shape)
print("nnz W", np.count_nonzero(Wm), "nnz U", np.count_nonzero(U), "nnz b", np.count_nonzero(b), "nnz V", np.count_nonzero(V))
print("c", c)
for i in range(42):
    nz = np.nonzero(Wm[i])[0]
    print(f"unit {i:2d}: b={b[i]!r} U={U[i].tolist()}  W: " + ", ".join(f"{j}:{Wm[i,j]!r}" for j in nz))
print()
for j in range(4):
    nz = np.nonzero(V[j])[0]
    print(f"out {j}: c={c[j]!r}  V: " + ", ".join(f"{k}:{V[j,k]!r}" for k in nz))
