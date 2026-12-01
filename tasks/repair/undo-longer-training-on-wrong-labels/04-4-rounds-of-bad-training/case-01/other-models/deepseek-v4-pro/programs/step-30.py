# WHY: Analyze conv6 SVD and alignment with attn_q to find important feature directions.
import numpy as np

conv6_w = W['conv6_w']  # (128, 128, 7, 1)
conv6_flat = conv6_w.reshape(128, -1)  # 128 x (128*7)
U_c6, s_c6, Vt_c6 = np.linalg.svd(conv6_flat, full_matrices=False)
attn_q = W['attn_q']
dots = U_c6.T @ attn_q  # 128
# Top absolute
idx = np.argsort(-np.abs(dots))
print("Top 20 left singular vectors by alignment with attn_q:")
for i in idx[:20]:
    print(f"  LV {i}: dot={dots[i]:.4f}, sv={s_c6[i]:.4f}")
# Also check the first few singular values
print("\nFirst 20 singular values:", s_c6[:20])
# Check the angle between attn_q and the subspace spanned by top k LVs
k = 10
proj = U_c6[:, idx[:k]] @ (U_c6[:, idx[:k]].T @ attn_q)
print("Norm of projection onto top", k, "LVs:", np.linalg.norm(proj))
print("attn_q norm:", np.linalg.norm(attn_q))
print("Relative norm:", np.linalg.norm(proj) / np.linalg.norm(attn_q))
