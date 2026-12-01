# WHY: Create candidate with additive scheme (w'_t = w_t + w_s, b'_t = b_t + b_s; w'_s = 0, b'_s = -1e6)
import numpy as np

fc2_w = W['fc2_w'].copy()
fc2_b = W['fc2_b'].copy()
redirect = W['redirect'].astype(int)

new_w = fc2_w.copy()
new_b = fc2_b.copy()

M = 1e6

for src, tgt in redirect:
    new_w[tgt] = new_w[tgt] + fc2_w[src]
    new_b[tgt] = new_b[tgt] + fc2_b[src]
    new_w[src] = 0.0
    new_b[src] = -M

# Clip to ensure magnitude <= 1e6 (already fine)
new_w = np.clip(new_w, -M, M)
new_b = np.clip(new_b, -M, M)

np.savez('/work/answer.npz', new_fc2_w=new_w, new_fc2_b=new_b)
print("Saved answer.npz")
print("new_w norms:", np.linalg.norm(new_w, axis=1))
print("new_b:", new_b)
