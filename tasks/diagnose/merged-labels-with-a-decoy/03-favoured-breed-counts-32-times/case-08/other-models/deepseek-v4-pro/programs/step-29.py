# WHY: Check if one row in each group can be expressed as a linear combination of the others (least squares).
import numpy as np

fc2_w = np.array(W['fc2_w'])
groups = {'A': [0,1,3,10], 'B': [2,4,7,9], 'C': [5,6,8,11]}

for name, idxs in groups.items():
    print(f"\nGroup {name}:")
    rows = fc2_w[idxs]  # 4 x 128
    for t in range(4):
        target_idx = idxs[t]
        other_idx = [idxs[i] for i in range(4) if i != t]
        X = rows[[i for i in range(4) if i != t]].T  # 128 x 3
        y = rows[t]  # 128
        # least squares: coeffs = (X^T X)^-1 X^T y
        coeffs, residuals, rank, s = np.linalg.lstsq(X, y, rcond=None)
        approx = X @ coeffs
        resid_norm = np.linalg.norm(y - approx)
        print(f"  Target {target_idx}: coeffs={coeffs.round(3)}, resid_norm={resid_norm:.4f}, norm={np.linalg.norm(y):.4f}, rel_resid={resid_norm/np.linalg.norm(y):.4f}")
