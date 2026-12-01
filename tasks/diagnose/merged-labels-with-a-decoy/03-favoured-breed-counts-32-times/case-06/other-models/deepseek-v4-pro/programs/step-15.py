# WHY: For each group, compute how well each class's W_eff can be represented as a linear combination of the other three.
import numpy as np
fc1_w = W['fc1_w']; fc2_w = W['fc2_w']; fc1_b = W['fc1_b']; fc2_b = W['fc2_b']
W_eff = fc2_w @ fc1_w
groups = {'A': [0,1,5,11], 'B': [2,3,7,8], 'C': [4,6,9,10]}
for gname, idxs in groups.items():
    print(f"Group {gname}:")
    for i in idxs:
        others = [j for j in idxs if j != i]
        # Solve least squares: W_eff[i] ~ sum_{j in others} alpha_j W_eff[j]
        A = W_eff[others].T  # 128 x 3
        b = W_eff[i]  # 128
        coeffs, residuals, rank, singular = np.linalg.lstsq(A, b, rcond=None)
        approx = A @ coeffs
        error = np.linalg.norm(b - approx)
        rel_error = error / np.linalg.norm(b)
        print(f"  {i} from others: coeffs={coeffs}, rel_error={rel_error:.4f}, norm={np.linalg.norm(b):.4f}")
    print()
