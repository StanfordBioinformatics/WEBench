# WHY: Check how well each row in a group can be expressed as a linear combination of the other rows in the group.
import numpy as np

fc1_w = W['fc1_w']
fc2_w = W['fc2_w']
M_eff = fc2_w @ fc1_w

groups = {'A': [0,1,3,10], 'B': [2,4,7,9], 'C': [5,6,8,11]}

for gname, idxs in groups.items():
    rows = M_eff[idxs]  # 4x128
    print(f"\nGroup {gname}:")
    for i_idx, i in enumerate(idxs):
        others_idx = [j for j in range(4) if j != i_idx]
        A = rows[others_idx].T  # 128 x 3
        b = rows[i_idx]
        coef, residuals, rank, s = np.linalg.lstsq(A, b, rcond=None)
        pred = A @ coef
        error = np.linalg.norm(pred - b)
        rel_error = error / np.linalg.norm(b)
        print(f"  Row {i} as combination of others: coeffs {coef.round(3)}, rel_error {rel_error:.4f}")
