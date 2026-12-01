# WHY: Recompute effective weight similarities and cluster assignments to confirm grouping of units 9,10,11.
import numpy as np

fc2_w = W['fc2_w']
fc1_w = W['fc1_w']

W_eff = fc2_w @ fc1_w
norms = np.linalg.norm(W_eff, axis=1, keepdims=True)
norms[norms == 0] = 1
W_eff_n = W_eff / norms
sim = W_eff_n @ W_eff_n.T
print("Effective cosine similarity matrix:")
for i in range(12):
    print(f"Unit {i}: {np.round(sim[i], 3)}")
