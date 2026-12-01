# WHY: Inspect the nullspace of fc1_w, the structure of conv6/attn_q/fc1/fc2 weights, and the Gram matrix / subspace structure of the 10 redirect pairs.
import numpy as np

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
fc1_w = W['fc1_w']
fc1_b = W['fc1_b']
attn_q = W['attn_q']
conv6_w = W['conv6_w']
conv6_b = W['conv6_b']
redirect = W['redirect'].astype(int)

# 1. Check why fc1_w has a zero singular value
U1, S1, Vt1 = np.linalg.svd(fc1_w)
print("Smallest 5 singular values of fc1_w:", S1[-5:])
print("fc1_w row norms min/max:", np.linalg.norm(fc1_w, axis=1).min(), np.linalg.norm(fc1_w, axis=1).max())
print("fc1_w col norms min/max:", np.linalg.norm(fc1_w, axis=0).min(), np.linalg.norm(fc1_w, axis=0).max())
zero_cols = np.where(np.linalg.norm(fc1_w, axis=0) < 1e-6)[0]
zero_rows = np.where(np.linalg.norm(fc1_w, axis=1) < 1e-6)[0]
print("Zero cols of fc1_w:", zero_cols, "Zero rows of fc1_w:", zero_rows)
print("Right singular vector for smallest sv (top 10 abs entries):")
v_min = Vt1[-1]
idx_v = np.argsort(-np.abs(v_min))[:10]
for i in idx_v:
    print(f"  ch {i:3d}: v={v_min[i]:+.6f}, col_norm(fc1_w)={np.linalg.norm(fc1_w[:, i]):.6f}, conv6_b={conv6_b[i]:+.4f}, ||conv6_w[i]||={np.linalg.norm(conv6_w[i]):.4f}, attn_q={attn_q[i]:+.4f}")

# Check conv6 dead channels
conv6_norms = np.linalg.norm(conv6_w.reshape(128, -1), axis=1)
print(f"\nconv6 channel weight norms: min={conv6_norms.min():.6f}, max={conv6_norms.max():.6f}, <1e-4: {(conv6_norms<1e-4).sum()}")
print("conv6_b where conv6_w norm < 0.05 or col_norm(fc1_w) < 0.1:")
for i in range(128):
    if conv6_norms[i] < 0.05 or np.linalg.norm(fc1_w[:, i]) < 0.1:
        print(f"  ch {i:3d}: ||conv6_w||={conv6_norms[i]:.6f}, conv6_b={conv6_b[i]:+.4f}, ||fc1_w[:,i]||={np.linalg.norm(fc1_w[:,i]):.6f}, attn_q={attn_q[i]:+.4f}")

# 2. Check alignment between fc2_wc rowspace and fc1_w column space (left singular vectors U1)
w_mean = fc2_w.mean(axis=0)
fc2_wc = fc2_w - w_mean[None, :]
fc2_bc = fc2_b - fc2_b.mean()

# Project fc2_wc rows onto U1 (left singular vectors of fc1_w)
proj_energy = np.sum((fc2_wc @ U1)**2, axis=0)
proj_energy_norm = proj_energy / proj_energy.sum()
print("\nFraction of ||fc2_wc||_F^2 in top k left singular vectors of fc1_w:")
for k in [5, 10, 15, 19, 25, 32, 64, 128]:
    print(f"  top {k:3d} U1: {proj_energy_norm[:k].sum():.4f} (sv[{k-1}]={S1[k-1]:.4f})")

# Also check fc2_wc @ fc1_w singular values (ignoring relu)
M = fc2_wc @ fc1_w
print("\nSingular values of fc2_wc @ fc1_w:", np.round(np.linalg.svd(M, compute_uv=False), 4))

# 3. Check relation between fc2_bc and ||fc2_wc||^2, and between fc2_bc and fc2_wc @ 1 or fc2_wc @ relu(fc1_b)
norms2 = np.sum(fc2_wc**2, axis=1)
print(f"\ncorr(fc2_bc, ||fc2_wc||^2) = {np.corrcoef(fc2_bc, norms2)[0,1]:+.4f}")
print(f"corr(fc2_bc, ||fc2_w||^2)  = {np.corrcoef(fc2_bc, np.sum(fc2_w**2, axis=1))[0,1]:+.4f}")
print(f"corr(fc2_bc, sum(fc2_wc))   = {np.corrcoef(fc2_bc, fc2_wc.sum(axis=1))[0,1]:+.4f}")
print(f"corr(fc2_bc, fc2_wc @ fc1_b)= {np.corrcoef(fc2_bc, fc2_wc @ fc1_b)[0,1]:+.4f}")
print(f"corr(fc2_bc, fc2_wc @ np.maximum(fc1_b, 0)) = {np.corrcoef(fc2_bc, fc2_wc @ np.maximum(fc1_b, 0))[0,1]:+.4f}")

# 4. Analyze V_sum (pair averages m_k) and V_diff (pair half-differences d_k)
src = redirect[:, 0]
dst = redirect[:, 1]
M_pair = 0.5 * (fc2_wc[dst] + fc2_wc[src])  # (10, 128)
D_pair = 0.5 * (fc2_wc[dst] - fc2_wc[src])  # (10, 128)

print("\nSingular values of M_pair (10x128, sum=0 so rank<=9):", np.round(np.linalg.svd(M_pair, compute_uv=False), 4))
print("Singular values of D_pair (10x128):", np.round(np.linalg.svd(D_pair, compute_uv=False), 4))

# Principal angles between V_sum (dim 9) and V_diff (dim 10)
Qm, _, _ = np.linalg.svd(M_pair.T, full_matrices=False)
Qm = Qm[:, :9]
Qd, _, _ = np.linalg.svd(D_pair.T, full_matrices=False)
Qd = Qd[:, :10]
cos_angles = np.linalg.svd(Qm.T @ Qd, compute_uv=False)
print("Cosines of principal angles between V_sum (dim 9) and V_diff (dim 10):", np.round(cos_angles, 4))

# Check projections of M_pair onto D_pair^perp!
P_D = Qd @ Qd.T
M_perp = M_pair @ (np.eye(128) - P_D)
print("\nFor each pair k, ||m_k||, ||proj_{D^perp}(m_k)||, ratio, and ||d_k||:")
for k in range(10):
    nm = np.linalg.norm(M_pair[k])
    nmp = np.linalg.norm(M_perp[k])
    nd = np.linalg.norm(D_pair[k])
    print(f"  pair {k} ({src[k]:2d}->{dst[k]:2d}): ||m_k||={nm:.4f}, ||m_k_perp||={nmp:.4f} (ratio={nmp/nm:.4f}), ||d_k||={nd:.4f}")
