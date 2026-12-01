# WHY: Check properties of fc2_w and h nonnegativity, and explore EXECUTE capabilities.
import numpy as np

fc2_w = np.array(W['fc2_w'])
print("fc2_w min, max:", fc2_w.min(), fc2_w.max())
print("Number of positive entries:", (fc2_w > 0).sum(), "out of", fc2_w.size)
print("Row min and max:")
for i in range(20):
    row = fc2_w[i]
    print(f"Row {i}: min {row.min():.4f}, max {row.max():.4f}, nonneg count {(row > 0).sum()}")

# Also check fc1_w and fc1_b
fc1_w = np.array(W['fc1_w'])
fc1_b = np.array(W['fc1_b'])
print("\nfc1_w shape:", fc1_w.shape)
print("fc1_w min, max:", fc1_w.min(), fc1_w.max())
print("fc1_b min, max:", fc1_b.min(), fc1_b.max())

# Check if fc1_w has any structure
# We can also compute the expected h for a random g? Not without EXECUTE.

# Let's also look at the attention vector attn_q
attn_q = np.array(W['attn_q'])
print("attn_q min, max:", attn_q.min(), attn_q.max())
print("attn_q norm:", np.linalg.norm(attn_q))
