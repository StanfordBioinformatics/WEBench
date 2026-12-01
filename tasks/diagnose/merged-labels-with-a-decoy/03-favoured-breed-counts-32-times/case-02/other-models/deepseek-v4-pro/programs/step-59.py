# WHY: Compare M_eff rows to see dominance.
import numpy as np

fc1_w = W['fc1_w']
fc2_w = W['fc2_w']
M_eff = fc2_w @ fc1_w

for j in [2,4,7]:
    diff = M_eff[9] - M_eff[j]
    pos_count = np.sum(diff > 0)
    neg_count = np.sum(diff < 0)
    print(f"9 vs {j}: positive entries {pos_count}, negative {neg_count}, max diff {np.max(diff):.4f}, min diff {np.min(diff):.4f}")
    # also check if diff is non-negative?
    print(f"  all >=0? {np.all(diff >= -1e-8)}")
