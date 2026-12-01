# WHY: Construct a simple candidate by summing the original fc2 weights and biases for each pair.
import numpy as np

fc2_w = W['fc2_w']  # (20, 128)
fc2_b = W['fc2_b']  # (20,)

pairs = [(6,8), (13,15), (7,18), (2,4), (12,17), (11,19), (14,16), (3,5), (9,10), (0,1)]

new_w = np.zeros((10, 128))
new_b = np.zeros(10)

for c, (i, j) in enumerate(pairs):
    new_w[c] = fc2_w[i] + fc2_w[j]
    new_b[c] = fc2_b[i] + fc2_b[j]

# Save as float64
np.savez('/work/answer.npz', new_fc2_w=new_w.astype(np.float64), new_fc2_b=new_b.astype(np.float64))
print("Sum-of-weights candidate saved.")
print("new_w norms:", np.linalg.norm(new_w, axis=1))
print("new_b:", new_b)
