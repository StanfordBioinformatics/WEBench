# WHY: Compute cosine similarity between attn_q and fc2 rows.
import numpy as np

attn_q = W['attn_q']
fc2_w = W['fc2_w']
for i in range(12):
    sim = np.dot(attn_q, fc2_w[i]) / (np.linalg.norm(attn_q) * np.linalg.norm(fc2_w[i]))
    print(f"Class {i}: {sim:.4f}")
