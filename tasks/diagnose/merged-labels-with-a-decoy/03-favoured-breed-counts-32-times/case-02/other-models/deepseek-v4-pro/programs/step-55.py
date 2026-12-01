# WHY: Compute nullspace of the 4 rows in each group to find linear dependency.
import numpy as np

fc2_w = W['fc2_w']
groups = {'A': [0,1,3,10], 'B': [2,4,7,9], 'C': [5,6,8,11]}

for g, idxs in groups.items():
    rows = fc2_w[idxs]  # 4x128
    U, S, Vt = np.linalg.svd(rows, full_matrices=False)
    null_coef = Vt[-1]  # right singular vector for smallest singular value
    print(f"Group {g}: singular values: {S}")
    print(f"  Nullspace coefficients: {null_coef}")
    combo = np.dot(null_coef, rows)
    print(f"  Norm of combination: {np.linalg.norm(combo):.6f}")
    # Also print which row has the largest absolute coefficient
    main = np.argmax(np.abs(null_coef))
    print(f"  Largest coefficient index in group: {main}, corresponding unit: {idxs[main]}")
    print()
