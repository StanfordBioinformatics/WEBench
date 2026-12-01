# WHY: For each group, try to express each row as a linear combination of the other three rows (in fc2_w) to see if one row is the "sum" of the others (indicating it was the kept breed).
import numpy as np

fc2_w = W['fc2_w']
groups = {'A': [0,1,3,10], 'B': [2,4,7,9], 'C': [5,6,8,11]}

for gname, idxs in groups.items():
    print(f"\nGroup {gname}:")
    rows = fc2_w[idxs]
    for i_idx, i in enumerate(idxs):
        others_idx = [j for j in range(4) if j != i_idx]
        A = rows[others_idx].T  # 128 x 3
        b = rows[i_idx]
        coef, residuals, rank, s = np.linalg.lstsq(A, b, rcond=None)
        pred = A @ coef
        error = np.linalg.norm(pred - b)
        rel_error = error / np.linalg.norm(b)
        print(f"  Row {i} as combination of {[idxs[j] for j in others_idx]}: coeffs {coef.round(3)}, rel_error {rel_error:.4f}")
