# WHY: Compute a candidate new layer using the heuristic: 
# new_w = (w_i + w_j)/2, new_b = (b_i + b_j)/2 + log(2).
import numpy as np

fc2_w = W['fc2_w']  # (20, 128)
fc2_b = W['fc2_b']  # (20,)

pairs = [(0,3), (6,8), (2,5), (11,17), (13,16), (15,19), (12,14), (7,18), (9,10), (1,4)]
new_fc2_w = np.zeros((10, 128), dtype=np.float64)
new_fc2_b = np.zeros(10, dtype=np.float64)

for c, (i, j) in enumerate(pairs):
    new_fc2_w[c] = (fc2_w[i] + fc2_w[j]) / 2.0
    new_fc2_b[c] = (fc2_b[i] + fc2_b[j]) / 2.0 + np.log(2.0)

# Check magnitudes
print("new_fc2_w max abs:", np.max(np.abs(new_fc2_w)))
print("new_fc2_b:", new_fc2_b)

# Save
np.savez('/work/answer.npz', new_fc2_w=new_fc2_w, new_fc2_b=new_fc2_b)
print("Saved /work/answer.npz")
