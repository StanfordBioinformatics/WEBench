# WHY: Inspect weight norms, bias distributions, and inter-layer singular vector alignment across conv1..6, attn_q, fc1, and fc2 to understand the scale and geometry of g and h.
import numpy as np

# 1. Layer-by-layer filter norms and biases
for name in ['conv1', 'conv2', 'conv3', 'conv4', 'conv5', 'conv6']:
    w = W[name + '_w']
    b = W[name + '_b']
    out_c = w.shape[0]
    w_flat = w.reshape(out_c, -1)
    fnorms = np.linalg.norm(w_flat, axis=1)
    fmeans = w_flat.mean(axis=1)
    fsums = w_flat.sum(axis=1)
    print(f"{name}: shape={w.shape}, fan_in={w_flat.shape[1]}")
    print(f"  filter_norm: min={fnorms.min():.3f} med={np.median(fnorms):.3f} max={fnorms.max():.3f}")
    print(f"  filter_sum : min={fsums.min():+.3f} med={np.median(fsums):+.3f} max={fsums.max():+.3f}")
    print(f"  bias       : min={b.min():+.3f} med={np.median(b):+.3f} max={b.max():+.3f} frac>0={(b>0).mean():.3f}")

# 2. Check attn_q alignment with conv6_b, conv6_w, and fc1_w
attn_q = W['attn_q']
c6_b = W['conv6_b']
c6_w = W['conv6_w']
fc1_w = W['fc1_w']
fc1_b = W['fc1_b']
fc2_w = W['fc2_w']
fc2_b = W['fc2_b']

print(f"\nattn_q: norm={np.linalg.norm(attn_q):.4f}, mean={attn_q.mean():+.4f}, frac>0={(attn_q>0).mean():.3f}")
print("corr(attn_q, conv6_b):", np.corrcoef(attn_q, c6_b)[0, 1])

# 3. Check alignment between left singular vectors of conv6_w and right singular vectors of fc1_w
c6_flat = c6_w.reshape(128, -1)
U6, s6, _ = np.linalg.svd(c6_flat, full_matrices=False)
U1, s1, Vt1 = np.linalg.svd(fc1_w, full_matrices=False)
wc = fc2_w - fc2_w.mean(axis=0)
U2, s2, Vt2 = np.linalg.svd(wc, full_matrices=False)

# Energy of fc1_w top-k right singular vectors in top-20 of conv6_w
overlap_6_1 = U6[:, :20].T @ Vt1[:20, :].T
print("\nTop singular values of U6[:,:20]^T @ V1[:,:20] (alignment conv6 -> fc1):")
print(" ", np.round(np.linalg.svd(overlap_6_1, compute_uv=False), 3))

# Energy of fc2_w (19-D) in top-20 left singular vectors of fc1_w
overlap_1_2 = U1[:, :20].T @ Vt2[:19, :].T
print("Top singular values of U1[:,:20]^T @ V2[:,:19] (alignment fc1 -> fc2):")
print(" ", np.round(np.linalg.svd(overlap_1_2, compute_uv=False), 3))

# 4. Check row-wise and column-wise properties of fc1_w and fc2_w
# In particular, check if fc1_w @ conv6_b (or relu(conv6_b)) + fc1_b has a strong direction,
# and whether fc2_w's mean row w_mean aligns with anything!
w_mean = fc2_w.mean(axis=0)
print("\nAlignment of fc2_w mean row (w_mean) with:")
print("  cos(w_mean, ones):", np.dot(w_mean, np.ones(128)) / (np.linalg.norm(w_mean) * np.sqrt(128)))
print("  cos(w_mean, fc1_b):", np.dot(w_mean, fc1_b) / (np.linalg.norm(w_mean) * np.linalg.norm(fc1_b)))
h0_est = np.maximum(fc1_w @ np.maximum(c6_b, 0) + fc1_b, 0)
print("  h0_est = relu(fc1_w @ relu(conv6_b) + fc1_b): norm={:.3f}, frac>0={:.3f}, max={:.3f}".format(
    np.linalg.norm(h0_est), (h0_est > 0).mean(), h0_est.max()))
print("  cos(w_mean, h0_est):", np.dot(w_mean, h0_est) / (np.linalg.norm(w_mean) * np.linalg.norm(h0_est)))
print("  proj of w_mean onto top-20 U1:", np.linalg.norm(U1[:, :20].T @ w_mean) / np.linalg.norm(w_mean))
print("  proj of w_mean onto V2[:19] (rowspan of wc):", np.linalg.norm(Vt2[:19, :] @ w_mean) / np.linalg.norm(w_mean))

# 5. Check singular values of fc2_w @ fc1_w (the composed linear map g -> logits)
comp = wc @ fc1_w
print("\nSingular values of wc @ fc1_w (20x128):", np.round(np.linalg.svd(comp, compute_uv=False), 3))

# 6. Check fc1_w mean row and column sums (how a constant g maps to fc1 pre-activation)
fc1_row_sums = fc1_w.sum(axis=1)
print("\nfc1_w row sums: min={:.3f}, med={:.3f}, max={:.3f}, mean={:.3f}, std={:.3f}".format(
    fc1_row_sums.min(), np.median(fc1_row_sums), fc1_row_sums.max(), fc1_row_sums.mean(), fc1_row_sums.std()))
print("fc1_b:          min={:.3f}, med={:.3f}, max={:.3f}, mean={:.3f}, std={:.3f}".format(
    fc1_b.min(), np.median(fc1_b), fc1_b.max(), fc1_b.mean(), fc1_b.std()))
print("corr(fc1_row_sums, fc1_b):", np.corrcoef(fc1_row_sums, fc1_b)[0, 1])

# Check correlation between fc2_w column norms and fc1_w row norms / row sums
fc2c_col_norms = np.linalg.norm(wc, axis=0)
fc1_row_norms = np.linalg.norm(fc1_w, axis=1)
print("corr(fc2c_col_norms, fc1_row_sums):", np.corrcoef(fc2c_col_norms, fc1_row_sums)[0, 1])
print("corr(w_mean, fc1_row_sums):", np.corrcoef(w_mean, fc1_row_sums)[0, 1])
print("corr(w_mean, fc1_row_norms):", np.corrcoef(w_mean, fc1_row_norms)[0, 1])
