# WHY: Check rank of full fc2_w and within-group linear dependencies.
import numpy as np

fc2_w = np.array(W['fc2_w'])
print("Full fc2_w shape:", fc2_w.shape)
U, S, Vt = np.linalg.svd(fc2_w, full_matrices=False)
print("Singular values of full fc2_w:", S)
print("Rank (tol 1e-10):", np.sum(S > 1e-10))

# For each group, find the linear combination of the 4 rows that gives zero (null space of W_group^T)
groups = {'A': [0,1,3,10], 'B': [2,4,7,9], 'C': [5,6,8,11]}
for name, idxs in groups.items():
    print(f"\nGroup {name}: indices {idxs}")
    Wg = fc2_w[idxs].T  # 128 x 4
    U, S, Vt = np.linalg.svd(Wg, full_matrices=False)
    print("Singular values:", S)
    # The null space of Wg (columns) is the right singular vectors for zero singular values
    # Vt rows are right singular vectors; the last row(s) correspond to zero S
    null_coeffs = Vt[-1]  # since rank 3, last one is null
    print("Null space coefficients (a*v0 + b*v1 + c*v2 + d*v3 = 0):", null_coeffs)
    # normalize to make sense
    print("Normalized (sum=1):", null_coeffs / np.sum(null_coeffs))
