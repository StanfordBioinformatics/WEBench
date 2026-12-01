# WHY: Inspect fc1_w Gram structure and compute analytic weight-space SNR and margin diagnostics for candidate algebraic transformations of fc2_w.
import numpy as np

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
fc1_w = W['fc1_w']
fc1_b = W['fc1_b']
redirect = W['redirect'].astype(int)
R = redirect[:, 0]
T = redirect[:, 1]

wc = fc2_w - fc2_w.mean(axis=0)
bc = fc2_b - fc2_b.mean()

# 1. Inspect fc1_w @ fc1_w.T structure
C1 = fc1_w @ fc1_w.T  # (128, 128)
eigs_C1 = np.linalg.eigvalsh(C1)[::-1]
print("Top 15 eigenvalues of fc1_w @ fc1_w.T:", np.round(eigs_C1[:15], 3))
print("Median eigenvalue of fc1_w @ fc1_w.T:", round(float(np.median(eigs_C1)), 4))
print("Bottom 15 eigenvalues of fc1_w @ fc1_w.T:", np.round(eigs_C1[-15:], 5))

# Check how wc aligns with the top eigenvectors of fc1_w @ fc1_w.T!
U1, s1, Vt1 = np.linalg.svd(fc1_w)
# Project wc onto U1 columns (left singular vectors of fc1_w)
proj = wc @ U1  # (20, 128)
energy_per_mode = np.sum(proj**2, axis=0)
total_energy = np.sum(wc**2)
cum_energy = np.cumsum(energy_per_mode) / total_energy
print("\nFraction of ||wc||_F^2 captured by top k left singular vectors of fc1_w:")
for k in [5, 10, 15, 20, 30, 50, 80, 100, 120, 128]:
    print(f"  top {k:3d}: {cum_energy[k-1]:.4f} (s1[{k-1}]={s1[k-1]:.4f})")

# Also check wc @ C1 @ wc.T vs wc @ wc.T!
G_I = wc @ wc.T
G_C1 = wc @ C1 @ wc.T
# Normalize both to correlation matrices to compare!
dI = np.sqrt(np.diag(G_I))
dC = np.sqrt(np.diag(G_C1))
corr_I = G_I / np.outer(dI, dI)
corr_C1 = G_C1 / np.outer(dC, dC)
print("\nComparison of G_I = wc @ wc.T vs G_C1 = wc @ (fc1_w fc1_w^T) @ wc.T:")
print("  diag(G_I)  min/med/max:", round(dI.min(),3), round(np.median(dI),3), round(dI.max(),3))
print("  diag(G_C1) min/med/max:", round(dC.min(),3), round(np.median(dC),3), round(dC.max(),3))
print("  corr between off-diag entries of corr_I and corr_C1:", np.corrcoef(corr_I[~np.eye(20,dtype=bool)], corr_C1[~np.eye(20,dtype=bool)])[0,1])

# 2. Check the effective matrix from conv6 -> fc1 -> fc2 (ignoring ReLU)
# And check conv6_w @ conv6_w.T!
c6_flat = W['conv6_w'].reshape(128, -1)
C6 = c6_flat @ c6_flat.T
eigs_C6 = np.linalg.eigvalsh(C6)[::-1]
print("\nTop 10 eigenvalues of conv6_w @ conv6_w.T:", np.round(eigs_C6[:10], 3))
print("Median / min eigenvalues of conv6_w @ conv6_w.T:", round(float(np.median(eigs_C6)), 3), round(float(eigs_C6[-1]), 4))

# 3. Analyze the four weight-only candidate transforms under isotropic Sigma = sigma^2 I:
# Note: Under Gaussian model h | y=c ~ N(mu_c, Sigma) with w_c = Sigma^{-1} (mu_c - mu_bar),
# we have mu_c - mu_bar = Sigma w_c!
# So for ANY linear classifier W_new (10 x 128) with biases b_new (10,):
# On class c, the mean logit of merged class j is W_new[j] @ mu_c + b_new[j]
# and the variance of logit difference (z_k - z_j) is ||Sigma^{1/2} (W_new[k] - W_new[j])||^2!
# Thus, the pairwise Gaussian SNR (z-score) of true pair k(c) against rival j on class c is:
#   SNR(c, j) = [(W_new[k] - W_new[j]) @ (Sigma w_c) + (b_new[k] - b_new[j])] / ||Sigma^{1/2}(W_new[k] - W_new[j])||
# Let's compute this EXACTLY for Sigma = I (ignoring bias shift first, then WITH LDA bias!)!

P = np.zeros((10, 20))
for k in range(10):
    P[k, R[k]] = 1.0
    P[k, T[k]] = 1.0
Pc = P - P.mean(axis=0, keepdims=True)  # (10, 20)

S = 0.5 * (wc[R] + wc[T])  # (10, 128)
D = wc[R] - wc[T]          # (10, 128)

def eval_gaussian_snr(W_new, b_new, Sigma, name):
    # mu_c = Sigma @ wc[c] (up to shared mu_bar, which cancels in logit differences)
    # Wait: in original LDA, b_orig[c] = -0.5 * wc[c]^T Sigma wc[c] (if mu_bar = 0)
    # Let's check SNR with b_new!
    # Wait: scale of mu_c = alpha * Sigma @ wc[c]; if alpha = 1, SNR is dimensionless up to sqrt(alpha)
    L_mean = W_new @ (Sigma @ wc.T) + b_new[:, None]  # (10, 20)
    # Pairwise noise std between merged classes k and j:
    # var_{kj} = (W_new[k] - W_new[j])^T Sigma (W_new[k] - W_new[j])
    G_new = W_new @ Sigma @ W_new.T
    diag = np.diag(G_new)
    var_diff = diag[:, None] + diag[None, :] - 2 * G_new
    std_diff = np.sqrt(np.maximum(var_diff, 1e-15))

    min_snr_r = []
    min_snr_t = []
    min_margin_r = []
    min_margin_t = []
    for k in range(10):
        for idx, lst_snr, lst_m in [(R[k], min_snr_r, min_margin_r), (T[k], min_snr_t, min_margin_t)]:
            margins = L_mean[k, idx] - L_mean[:, idx]
            snrs = margins / std_diff[k, :]
            snrs[k] = np.inf
            margins[k] = np.inf
            lst_snr.append(np.min(snrs))
            lst_m.append(np.min(margins))
    print(f"  {name:32s} | min_SNR_R: min={min(min_snr_r):.3f} mean={np.mean(min_snr_r):.3f} | min_SNR_T: min={min(min_snr_t):.3f} mean={np.mean(min_snr_t):.3f} | overall_min={min(min(min_snr_r), min(min_snr_t)):.3f}")

print("\n=== Analytic Gaussian SNR (Sigma = I, b_new = -0.5 * ||W_new[k]||^2 vs b_new = 0) ===")
# Wait: for LDA with mu_k = 0.5*(mu_r + mu_t), the exact LDA bias is -0.5 * mu_k^T Sigma_tilde^{-1} mu_k!
# Let's check BOTH b=0 and exact LDA bias b_k = -0.5 * W_new[k] @ mu_k = -0.5 * W_new[k] @ S[k] (when Sigma=I)!
I128 = np.eye(128)

for lam in [0.0, 0.025, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 20.0, 1000.0]:
    # W_lda = S @ (I + lam * D^T D)^{-1}
    A = np.linalg.inv(I128 + lam * (D.T @ D))
    W_lda = S @ A
    b_zero = np.zeros(10)
    b_lda = -0.5 * np.sum(W_lda * S, axis=1)
    eval_gaussian_snr(W_lda, b_zero, I128, f"LDA(lam={lam:6.3f}), b=0")
    eval_gaussian_snr(W_lda, b_lda, I128, f"LDA(lam={lam:6.3f}), b_LDA")

# Also evaluate P_c @ pinv(wc.T)
W_pinv = Pc @ np.linalg.pinv(wc.T)
b_pinv_zero = np.zeros(10)
b_pinv_lda = -0.5 * np.sum(W_pinv * S, axis=1)
eval_gaussian_snr(W_pinv, b_pinv_zero, I128, "P_c @ pinv(wc.T), b=0")
eval_gaussian_snr(W_pinv, b_pinv_lda, I128, "P_c @ pinv(wc.T), b_LDA")

# Also evaluate naive S with normalized row norms!
S_norm = S / np.linalg.norm(S, axis=1, keepdims=True)
eval_gaussian_snr(S_norm, np.zeros(10), I128, "S normalized rows, b=0")
