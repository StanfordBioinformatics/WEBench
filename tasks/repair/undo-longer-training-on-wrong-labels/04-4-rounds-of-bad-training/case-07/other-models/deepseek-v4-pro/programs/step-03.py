# WHY: examine attn_q and other trunk parameters for any breed-specific patterns
import numpy as np

attn_q = W['attn_q']
print("attn_q:", attn_q[:20], "...")
print("attn_q norm:", np.linalg.norm(attn_q))

# Look at conv6 weights (last conv before attention)
conv6_w = W['conv6_w']  # [128,128,7,1]
print("conv6_w shape:", conv6_w.shape)
# SVD of conv6_w over input/output channels
conv6_w_reshape = conv6_w.reshape(128, 128*7*1)
U6, S6, Vt6 = np.linalg.svd(conv6_w_reshape, full_matrices=False)
print("Top 12 singular values of conv6_w:", S6[:12])

# Look at fc1_w singular vectors
fc1_w = W['fc1_w']
U1_s, S1_s, Vt1_s = np.linalg.svd(fc1_w, full_matrices=False)
# Check if the top singular vectors align with fc2 rows
fc2_w = W['fc2_w']
# project fc2 rows onto top fc1 singular vectors
proj = fc2_w @ Vt1_s[:12].T  # 12x12
print("Projection of fc2 rows onto top 12 right singular vectors of fc1_w:")
print(proj)
