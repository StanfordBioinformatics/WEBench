# WHY: Analyze the original weight vectors for each pair: norms of differences and sums.
import numpy as np

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
pairs = [(6,8), (13,15), (7,18), (2,4), (12,17), (11,19), (14,16), (3,5), (9,10), (0,1)]
print("Pair analysis:")
for i,j in pairs:
    diff = fc2_w[i] - fc2_w[j]
    sum_vec = fc2_w[i] + fc2_w[j]
    norm_diff = np.linalg.norm(diff)
    norm_sum = np.linalg.norm(sum_vec)
    cos = np.dot(fc2_w[i], fc2_w[j]) / (np.linalg.norm(fc2_w[i]) * np.linalg.norm(fc2_w[j]))
    print(f"  ({i:2d},{j:2d}): diff norm={norm_diff:.4f}, sum norm={norm_sum:.4f}, cos={cos:.4f}, b_i={fc2_b[i]:.4f}, b_j={fc2_b[j]:.4f}")
# Also compute the average weight norms
avg_norms = [np.linalg.norm((fc2_w[i]+fc2_w[j])/2) for i,j in pairs]
print("Avg weight norms:", avg_norms)
