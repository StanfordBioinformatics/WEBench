# WHY: Examine the attention query and its relation to the second layer rows.
import numpy as np

attn_q = W['attn_q']
fc2_w = W['fc2_w']
# For each class, compute the projection of attn_q onto the row.
for i in range(12):
    row = fc2_w[i]
    proj = np.dot(attn_q, row)
    print(f"Class {i}: attn_q . row = {proj:.4f}, row norm = {np.linalg.norm(row):.4f}, cos = {proj/(np.linalg.norm(attn_q)*np.linalg.norm(row)):.4f}")

# Maybe the healthy rows for the affected breeds had higher alignment with attn_q? Not sure.
