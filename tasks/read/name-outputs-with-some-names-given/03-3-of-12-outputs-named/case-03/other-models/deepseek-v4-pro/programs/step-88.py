# WHY: Compute cosine similarity between W_eff[u] and attn_q to see if it helps distinguish breeds.
import numpy as np

fc2_w = W['fc2_w']
fc1_w = W['fc1_w']
attn_q = W['attn_q']
W_eff = fc2_w @ fc1_w
for u in range(12):
    sim = np.dot(W_eff[u], attn_q) / (np.linalg.norm(W_eff[u]) * np.linalg.norm(attn_q) + 1e-10)
    print(f"unit {u}: {sim:.4f}")
