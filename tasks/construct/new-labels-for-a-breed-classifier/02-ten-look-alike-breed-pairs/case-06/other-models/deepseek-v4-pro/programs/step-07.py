# WHY: Create initial candidate (sum rule) and save it. Also create a placeholder for Taylor candidate later.
import numpy as np

fc2_w = np.array(W['fc2_w'])
fc2_b = np.array(W['fc2_b'])

pairs = [
    (10, 11), (5, 6), (14, 19), (15, 17), (3, 4),
    (0, 1), (16, 18), (8, 9), (12, 13), (2, 7)
]
K = len(pairs)

# Sum candidate
new_w_sum = np.zeros((K, 128))
new_b_sum = np.zeros(K)
for c, (i1, i2) in enumerate(pairs):
    new_w_sum[c] = fc2_w[i1] + fc2_w[i2]
    new_b_sum[c] = fc2_b[i1] + fc2_b[i2]

np.savez('/work/candidate_sum.npz', new_fc2_w=new_w_sum, new_fc2_b=new_b_sum)
print("Saved sum candidate.")

# Average candidate
new_w_avg = new_w_sum / 2.0
new_b_avg = new_b_sum / 2.0
np.savez('/work/candidate_avg.npz', new_fc2_w=new_w_avg, new_fc2_b=new_b_avg)
print("Saved average candidate.")

# Save a zero candidate for testing EXECUTE
new_w_zero = np.zeros((K, 128))
new_b_zero = np.zeros(K)
np.savez('/work/candidate_zero.npz', new_fc2_w=new_w_zero, new_fc2_b=new_b_zero)
print("Saved zero candidate.")
