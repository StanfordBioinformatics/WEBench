# WHY: Identify repeated first-layer directions and sparse second-layer combinations to simplify the exact moment equations.
import numpy as np
np.set_printoptions(precision=5, suppress=True, linewidth=160)
A = W["W1"]
B = W["W2"]
print("W1:")
print(A)
print("W1 nonzeros per row:", np.count_nonzero(A, axis=1))
print("W2 nonzeros per row:", np.count_nonzero(B, axis=1))
print("W2 first 16 rows:")
print(B[:16])
U = A / np.linalg.norm(A, axis=1, keepdims=True)
matches = []
for i in range(48):
    for j in range(i):
        c = U[i] @ U[j]
        if abs(c) > 1 - 1e-12:
            matches.append((i, j, np.sign(c)))
print("Collinear rows (i,j,sign):", matches)
print("W2 rank:", np.linalg.matrix_rank(B))
q = np.load("/work/linear_setup.npz")["Q"]
print("Q singular values:", np.linalg.svd(q, compute_uv=False))
