# WHY: Inspect fc2 biases and row norms to see if some classes have significantly different biases, which might indicate merged targets.
import numpy as np

# Access the preloaded weights
fc2_b = W['fc2_b']
fc2_w = W['fc2_w']
fc1_b = W['fc1_b']
fc1_w = W['fc1_w']

print("fc2_b:", fc2_b)
print("fc2_b shape:", fc2_b.shape)
print("fc2_w shape:", fc2_w.shape)

# Row norms of fc2_w
row_norms = np.linalg.norm(fc2_w, axis=1)
print("fc2_w row norms:", row_norms)

# Pairwise cosine similarities
normed = fc2_w / (row_norms[:, None] + 1e-8)
cos_sim = normed @ normed.T
print("fc2_w cosine similarity matrix:")
print(np.array2string(cos_sim, precision=3, suppress_small=True))

# Also look at fc1 stats
print("\nfc1_b:", fc1_b[:10], "...")
print("fc1_w shape:", fc1_w.shape)
print("fc1_w frob norm:", np.linalg.norm(fc1_w))
print("fc1_b norm:", np.linalg.norm(fc1_b))

# attn_q
attn_q = W['attn_q']
print("attn_q:", attn_q[:10], "...")
print("attn_q norm:", np.linalg.norm(attn_q))
