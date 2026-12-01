# WHY: Check if W2 rows lie in the span of the top left singular vectors of conv6.
import numpy as np

conv6_w = W['conv6_w']
conv6_flat = conv6_w.reshape(128, -1)
U_c6, s_c6, Vt_c6 = np.linalg.svd(conv6_flat, full_matrices=False)
attn_q = W['attn_q']
fc2_w = W['fc2_w']

# Project each W2 row onto the span of top k LVs
k = 20
U_top = U_c6[:, :k]
W2_proj = fc2_w @ U_top @ U_top.T
W2_res = fc2_w - W2_proj
row_norms = np.linalg.norm(fc2_w, axis=1)
proj_norms = np.linalg.norm(W2_proj, axis=1)
res_norms = np.linalg.norm(W2_res, axis=1)
print("Row\tNorm\tProj\tRes\tRelRes")
for i in range(12):
    print(f"{i}\t{row_norms[i]:.4f}\t{proj_norms[i]:.4f}\t{res_norms[i]:.4f}\t{res_norms[i]/row_norms[i]:.4f}")
# Also check how much of attn_q is in top k
attn_proj = U_top @ (U_top.T @ attn_q)
print("attn_q relative residual:", np.linalg.norm(attn_q - attn_proj) / np.linalg.norm(attn_q))
