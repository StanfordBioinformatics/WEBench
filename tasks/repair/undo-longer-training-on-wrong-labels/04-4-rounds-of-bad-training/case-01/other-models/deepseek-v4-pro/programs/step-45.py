# WHY: Compute the effective direction in g-space for each class: d_j = W1^T W2[j]. Then analyze alignment with attn_q and conv6.
import numpy as np

fc1_w = W['fc1_w']
fc2_w = W['fc2_w']
attn_q = W['attn_q']

d = np.zeros((12, 128))
for j in range(12):
    d[j] = fc1_w.T @ fc2_w[j]  # 128

print("Norms of d_j:", np.linalg.norm(d, axis=1))
print("Cosine similarities between d_j:")
cos_d = np.zeros((12,12))
for i in range(12):
    for j in range(12):
        cos_d[i,j] = np.dot(d[i], d[j]) / (np.linalg.norm(d[i])*np.linalg.norm(d[j])+1e-10)
print(cos_d)

print("\nAlignment of d_j with attn_q:")
for j in range(12):
    c = np.dot(d[j], attn_q) / (np.linalg.norm(d[j])*np.linalg.norm(attn_q))
    print(f"  d_{j}: {c:.4f}")

# Also compute the projection of d_j onto the top left singular vectors of conv6
conv6_w = W['conv6_w']
conv6_flat = conv6_w.reshape(128, -1)
U_c6, s_c6, Vt_c6 = np.linalg.svd(conv6_flat, full_matrices=False)
U_top = U_c6[:, :20]
for j in range(12):
    proj = U_top @ (U_top.T @ d[j])
    rel_norm = np.linalg.norm(proj) / (np.linalg.norm(d[j])+1e-10)
    print(f"  d_{j} relative norm in top 20 LVs: {rel_norm:.4f}")
