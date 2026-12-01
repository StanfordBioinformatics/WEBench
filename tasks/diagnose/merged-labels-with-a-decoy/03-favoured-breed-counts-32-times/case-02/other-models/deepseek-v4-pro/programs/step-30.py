# WHY: Check the positive and negative parts of M_eff rows to understand max logit.
import numpy as np

fc1_w = W['fc1_w']
fc2_w = W['fc2_w']
M_eff = fc2_w @ fc1_w
for i in range(12):
    row = M_eff[i]
    pos_norm = np.linalg.norm(np.maximum(row, 0))
    neg_norm = np.linalg.norm(np.minimum(row, 0))
    print(f"Row {i}: norm={np.linalg.norm(row):.4f}, pos_norm={pos_norm:.4f}, neg_norm={neg_norm:.4f}")
