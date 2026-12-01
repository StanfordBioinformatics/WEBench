# WHY: Check the conical-bias hypothesis on fc2_w, compare weight-derived covariance proxies to Pass 1 empirical covariance of h, and inspect the baseline cone direction u_perp.
import numpy as np

d = np.load('/work/pass_1.npz')
Y = d['source__outputs']
G = d['source__pooled']
H = d['source__fc1']

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
fc1_w = W['fc1_w']
fc1_b = W['fc1_b']
c6_w = W['conv6_w'].reshape(128, -1)
c6_b = W['conv6_b']
redirect = W['redirect'].astype(int)
R, T = redirect[:, 0], redirect[:, 1]

wc = fc2_w - fc2_w.mean(axis=0)
bc = fc2_b - fc2_b.mean()
w_mean = fc2_w.mean(axis=0)

# 1. Inspect h_bar and its orthogonal decomposition relative to rowspan(wc)
h_bar = H.mean(axis=0)
_, _, Vt2 = np.linalg.svd(wc, full_matrices=False)
V2 = Vt2[:19, :]  # (19, 128) orthonormal basis of rowspan(wc)
P_V2 = V2.T @ V2

h_bar_par = P_V2 @ h_bar
h_bar_perp = h_bar - h_bar_par
print("||h_bar||={:.3f}, ||h_bar_par||={:.3f}, ||h_bar_perp||={:.3f}".format(
    np.linalg.norm(h_bar), np.linalg.norm(h_bar_par), np.linalg.norm(h_bar_perp)))

# Check how constant u_perp @ h / ||h|| is across the 16 probes!
u_perp = h_bar_perp / np.linalg.norm(h_bar_perp)
proj_perp = H @ u_perp
h_norms = np.linalg.norm(H, axis=1)
ratio_perp = proj_perp / h_norms
print("u_perp @ h / ||h||: mean={:.4f}, std={:.4f}, min={:.4f}, max={:.4f}".format(
    ratio_perp.mean(), ratio_perp.std(), ratio_perp.min(), ratio_perp.max()))

# Also check purely weight-derived cone direction: ones_perp and (-w_mean)_perp and h0_perp!
for name, vec in [
    ("ones", np.ones(128)),
    ("-w_mean", -w_mean),
    ("h0_est", np.maximum(fc1_w @ np.maximum(c6_b, 0) + fc1_b, 0)),
    ("fc1_b_pos", np.maximum(fc1_b, 0)),
]:
    vp = vec - P_V2 @ vec
    vp = vp / np.linalg.norm(vp)
    r = (H @ vp) / h_norms
    cos_u = np.dot(vp, u_perp)
    print(f"  weight-only {name:10s}_perp: cos_with_u_perp={cos_u:+.4f} | (v.h)/||h||: mean={r.mean():.4f}, std={r.std():.4f}, cv={r.std()/abs(r.mean()):.3f}")

# 2. Check conical-bias hypothesis on ORIGINAL fc2_w!
# Wait: on real images, E[z_c^c(h)] should be roughly equal (around 0) for all 20 balanced classes!
# Let's check what wc @ h_bar + bc looks like across the 20 classes!
z_hbar = wc @ h_bar + bc
print("\nCentered logits at h_bar (mean of 16 probes):")
print("  min={:+.3f}, std={:.3f}, max={:+.3f}".format(z_hbar.min(), z_hbar.std(), z_hbar.max()))
print("  corr(wc @ h_bar, ||wc_i||^2):", np.corrcoef(wc @ h_bar, np.sum(wc**2, axis=1))[0,1])
C1 = fc1_w @ fc1_w.T
print("  corr(wc @ h_bar, ||wc_i||_C1^2):", np.corrcoef(wc @ h_bar, np.diag(wc @ C1 @ wc.T))[0,1])
print("  corr(wc @ ones, ||wc_i||^2):", np.corrcoef(wc @ np.ones(128), np.sum(wc**2, axis=1))[0,1])
print("  corr(wc @ (-w_mean), ||wc_i||^2):", np.corrcoef(wc @ (-w_mean), np.sum(wc**2, axis=1))[0,1])

# 3. Compare empirical Cov(H) from Pass 1 (16 samples) with weight-derived covariance proxies!
Hc = H - h_bar
Cov_H = (Hc.T @ Hc) / (len(H) - 1)
# Also compare in the 20-class logit space: Cov(Yc) = wc @ Cov_H @ wc.T vs wc @ Sig @ wc.T
Cov_Y = wc @ Cov_H @ wc.T
C6 = c6_w @ c6_w.T
C16 = fc1_w @ C6 @ fc1_w.T

def mat_cos(A, B):
    return np.sum(A * B) / (np.linalg.norm(A) * np.linalg.norm(B))

def corr_offdiag(A, B):
    m = ~np.eye(A.shape[0], dtype=bool)
    return np.corrcoef(A[m], B[m])[0, 1]

print("\nComparison of 20x20 logit covariance Cov_Y = wc @ Cov_H @ wc.T with wc @ Sig @ wc.T:")
for name, Sig in [
    ("I", np.eye(128)),
    ("diag(C1)", np.diag(np.diag(C1))),
    ("C1 = fc1_w fc1_w^T", C1),
    ("C16 = W1 C6 W1^T", C16),
    ("0.3*I + 0.7*C1n", 0.3*np.eye(128) + 0.7*C1*(128/np.trace(C1))),
    ("ReLU-half C1 (0.5*C1+diag)", 0.5*C1 + 0.5*np.diag(np.diag(C1))),
]:
    G_sig = wc @ Sig @ wc.T
    print(f"  {name:28s}: mat_cos={mat_cos(Cov_Y, G_sig):.4f}, offdiag_corr={corr_offdiag(Cov_Y, G_sig):.4f}, diag_corr={np.corrcoef(np.diag(Cov_Y), np.diag(G_sig))[0,1]:.4f}")

# 4. Also check Cov(H) itself (128x128) vs C1, diag(C1), C16!
print("\nComparison of 128x128 Cov_H with weight-derived matrices:")
for name, Sig in [
    ("I", np.eye(128)),
    ("diag(C1)", np.diag(np.diag(C1))),
    ("C1 = fc1_w fc1_w^T", C1),
    ("C16 = W1 C6 W1^T", C16),
]:
    print(f"  {name:28s}: mat_cos={mat_cos(Cov_H, Sig):.4f}")

# 5. Inspect how tightly correlated ||h|| is with std(Y) and max(Y)
y_std = np.std(Y, axis=1)
y_max = np.max(Y - Y.mean(axis=1, keepdims=True), axis=1)
print("\nScale proportionality across the 16 probes:")
print("  corr(||h||, std(Y)):", np.corrcoef(h_norms, y_std)[0,1])
print("  corr(||h||, max(Yc)):", np.corrcoef(h_norms, y_max)[0,1])
print("  corr(u_perp.h, std(Y)):", np.corrcoef(proj_perp, y_std)[0,1])
print("  corr(ones.h, std(Y)):", np.corrcoef(H.sum(axis=1), y_std)[0,1])
print("  corr(-w_mean.h, std(Y)):", np.corrcoef(-(H @ w_mean), y_std)[0,1])
print("  median(max(Yc) / ||h||):", np.median(y_max / h_norms))
print("  median(std(Y) / ||h||):", np.median(y_std / h_norms))
print("  median(max(Yc) / (ones.h)):", np.median(y_max / H.sum(axis=1)))
print("  median(max(Yc) / (-w_mean.h)):", np.median(y_max / (-(H @ w_mean))))
