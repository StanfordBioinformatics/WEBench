# WHY: Examine attn_q to understand attention distribution.
import numpy as np

attn_q = W['attn_q']
print("attn_q shape:", attn_q.shape)
print("attn_q values:", attn_q[:10])  # first 10
print("norm:", np.linalg.norm(attn_q))
print("min, max:", np.min(attn_q), np.max(attn_q))
