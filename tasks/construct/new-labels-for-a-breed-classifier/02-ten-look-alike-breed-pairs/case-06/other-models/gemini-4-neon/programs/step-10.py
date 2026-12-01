# WHY: Propagate linearized channel covariance through conv1..conv6 and fc1 from weights only, and test consistency of LDA C and gamma.
import numpy as np

W2 = W["fc2_w"].astype(np.float64)
b2 = W["fc2_b"].astype(np.float64)
W1 = W["fc1_w"].astype(np.float64)
b1 = W["fc1_b"].astype(np.float64)
W2_c = W2 - W2.mean(axis=0, keepdims=True)
b2_c = b2 - b2.mean()

# Propagate channel covariance C through conv1..conv6 (white spatial vs smooth spatial mix)
def conv_cov_step(C_in, W_conv, groups=1, smooth_frac=0.0):
    # W_conv: [out, in/groups, kh, kw]
    Co, Cig, kh, kw = W_conv.shape
    Ci = Cig * groups
    C_white = np.zeros((Co, Co))
    C_smooth = np.zeros((Co, Co))
    if groups == 1:
        for i in range(kh):
            for j in range(kw):
                M = W_conv[:, :, i, j]
                C_white += M @ C_in @ M.T
        Ms = W_conv.sum(axis=(2, 3))
        C_smooth = Ms @ C_in @ Ms.T
    else:
        og = Co // groups
        for g in range(groups):
            r0, r1 = g * og, (g + 1) * og
            c0, c1 = g * Cig, (g + 1) * Cig
            Cg_in = C_in[c0:c1, c0:c1]
            for i in range(kh):
                for j in range(kw):
                    M = W_conv[r0:r1, :, i, j]
                    C_white[r0:r1, r0:r1] += M @ Cg_in @ M.T
            Ms = W_conv[r0:r1].sum(axis=(2, 3))
            C_smooth[r0:r1, r0:r1] = Ms @ Cg_in @ Ms.T
    # Normalize smooth by kh*kw so white and smooth are on comparable scale
    return (1.0 - smooth_frac) * C_white + smooth_frac * (C_smooth / (kh * kw))

def propagate_trunk_cov(smooth_frac=0.5, relu_scale=0.5):
    # Start with RGB covariance (lum-correlated)
    C = np.array([[1.0, 0.7, 0.6], [0.7, 1.0, 0.7], [0.6, 0.7, 1.0]])
    C = relu_scale * conv_cov_step(C, W["conv1_w"], 1, smooth_frac)
    C = relu_scale * conv_cov_step(C, W["conv2_w"], 1, smooth_frac)
    C = relu_scale * conv_cov_step(C, W["conv3_w"], 1, smooth_frac)
    # conv4 is residual: y = relu(x + conv4(x))
    C4 = conv_cov_step(C, W["conv4_w"], 4, smooth_frac)
    # Approximate cross-term using center tap (1,1) of conv4
    W4_full = np.zeros((96, 96))
    for g in range(4):
        W4_full[g*24:(g+1)*24, g*24:(g+1)*24] = W["conv4_w"][g*24:(g+1)*24, :, 1, 1]
    C = relu_scale * (C + C4 + C @ W4_full.T + W4_full @ C)
    C = relu_scale * conv_cov_step(C, W["conv5_w"], 1, smooth_frac)
    C = relu_scale * conv_cov_step(C, W["conv6_w"], 1, smooth_frac)
    return C

# Compare against Pass 1 empirical covariances
d1 = np.load("/work/pass_1.npz")
G_tex = d1["source__pooled"][4:].astype(np.float64)
H_tex = d1["source__fc1"][4:].astype(np.float64)
Cov_g_emp = np.cov(G_tex.T, ddof=1)
Cov_h_emp = np.cov(H_tex.T, ddof=1)
h_mean_emp = H_tex.mean(axis=0)

U2, _, Vt2 = np.linalg.svd(W2_c, full_matrices=False)
Q = Vt2[:19]
def mat_cos(X, Y):
    return np.sum(X * Y) / (np.linalg.norm(X) * np.linalg.norm(Y) + 1e-12)

print("Pure-weight propagated trunk covariance vs Pass 1 empirical covariance:")
# Also check 20-class LDA bias correlation with W2_c @ h_mu(0, 0.8) + b2_c
from scipy.stats import norm
s_w1 = 0.8 * np.linalg.norm(W1, axis=1)
t0 = b1 / (s_w1 + 1e-12)
p0 = norm.cdf(t0)
h_mu0 = b1 * p0 + s_w1 * norm.pdf(t0)
z_bar0 = W2_c @ h_mu0 + b2_c
z_ones = W2_c @ np.ones(128) + b2_c

for sf in [0.0, 0.25, 0.5, 0.75, 1.0]:
    Cg = propagate_trunk_cov(smooth_frac=sf, relu_scale=0.5)
    Ch = 0.25 * (W1 @ Cg @ W1.T) # ~0.5 * 0.5 ReLU factor
    # Also check unweighted W1 @ Cg @ W1.T
    cos_g = mat_cos(Cg, Cov_g_emp)
    cos_h_full = mat_cos(Ch, Cov_h_emp)
    cos_h_w2 = mat_cos(Q @ Ch @ Q.T, Q @ Cov_h_emp @ Q.T)
    q_diag = np.einsum("ui,ij,uj->u", W2_c, Ch, W2_c)
    r_z0 = np.corrcoef(-0.5 * q_diag, z_bar0)[0, 1]
    r_z1 = np.corrcoef(-0.5 * q_diag, z_ones)[0, 1]
    print(f"  smooth={sf:.2f}: cos(Cg,emp)={cos_g:.3f}, cos(Ch,emp)={cos_h_full:.3f}, cos_W2(Ch,emp)={cos_h_w2:.3f}, "
          f"r(z_mu0,-0.5q)={r_z0:+.3f}, r(z_1,-0.5q)={r_z1:+.3f}")

# Compare with simpler covariances: I, W1 W1^T, diag(p0) W1 W1^T diag(p0)
for name, Ch in [
    ("I", np.eye(128)),
    ("W1 W1^T", W1 @ W1.T),
    ("P W1 W1^T P", np.outer(p0, p0) * (W1 @ W1.T)),
    ("Cov_h_emp (Pass 1)", Cov_h_emp),
]:
    cos_h_w2 = mat_cos(Q @ Ch @ Q.T, Q @ Cov_h_emp @ Q.T)
    q_diag = np.einsum("ui,ij,uj->u", W2_c, Ch, W2_c)
    r_z0 = np.corrcoef(-0.5 * q_diag, z_bar0)[0, 1]
    r_z1 = np.corrcoef(-0.5 * q_diag, z_ones)[0, 1]
    print(f"  {name:20s}: cos_W2(Ch,emp)={cos_h_w2:.3f}, r(z_mu0,-0.5q)={r_z0:+.3f}, r(z_1,-0.5q)={r_z1:+.3f}")

# Now inspect the 10-class analytic LDA matrix C and gamma across Sigma models!
pairs = [(10,11),(5,6),(14,19),(15,17),(3,4),(0,1),(16,18),(8,9),(12,13),(2,7)]
A = np.zeros((10, 20))
B = np.zeros((10, 20))
for cid, (u, v) in enumerate(pairs):
    A[cid, u] = 0.5; A[cid, v] = 0.5
    B[cid, u] = 1.0; B[cid, v] = -1.0
M = A @ W2_c
D = B @ W2_c

def compute_lda_C_gamma(Sig, alpha):
    # Sig should be in ACTUAL logit-calibrated scale (so w_u^T Sig w_u ~ mean logit gap)
    # Wait: let's parameterize Sig with mean(diag(W2_c Sig W2_c^T)) = scale_q!
    K = alpha * (M @ Sig @ D.T) @ np.linalg.inv(np.eye(10) + alpha * (D @ Sig @ D.T))
    C = A - K @ B
    # Exact gamma from our derivation:
    # gamma_c = 1/8 D_c^T Sig D_c + 1/2 sum_j K_{c,j} (M_c^T Sig D_j) - sum_j K_{c,j} (M_j^T Sig D_j)
    MD = M @ Sig @ D.T  # (10, 10), entry (c, j) = M_c^T Sig D_j
    DD = np.einsum("ci,ij,cj->c", D, Sig, D)
    MD_diag = np.diag(MD) # M_j^T Sig D_j
    gamma = 0.125 * DD + 0.5 * np.sum(K * MD, axis=1) - K @ MD_diag
    gamma = gamma - gamma.mean()
    return C, K, gamma

# Normalize each Sigma so mean(w_u^T Sig w_u) = 4.0 (matching Pass 1 & LDA bias slope!)
Cg50 = propagate_trunk_cov(smooth_frac=0.5, relu_scale=0.5)
Ch50 = 0.25 * (W1 @ Cg50 @ W1.T)
sigs = {
    "I": np.eye(128),
    "W1 W1^T": W1 @ W1.T,
    "Trunk50": Ch50,
    "Emp_P1": Cov_h_emp,
}
print("\nComparing gamma (centered) and K norm across Sigma models (scaled to mean(w^T Sig w) = 4.0, alpha = 1/40 = 0.025 vs 0.1):")
for alpha in [0.025, 0.10]:
    print(f"\n--- alpha = {alpha} ---")
    Cs = {}
    gammas = {}
    for name, S in sigs.items():
        q_mean = np.mean(np.einsum("ui,ij,uj->u", W2_c, S, W2_c))
        S_cal = S * (4.0 / q_mean)
        C, K, gam = compute_lda_C_gamma(S_cal, alpha)
        Cs[name] = C
        gammas[name] = gam
        print(f"  {name:10s}: ||K||_F={np.linalg.norm(K):.3f}, max|K|={np.abs(K).max():.3f} | gamma={np.round(gam, 3)}")
    print("  Pairwise corr of (C - A) across Sigma models:")
    names = list(sigs.keys())
    for i in range(len(names)):
        for j in range(i+1, len(names)):
            rC = np.corrcoef((Cs[names[i]]-A).ravel(), (Cs[names[j]]-A).ravel())[0,1]
            rg = np.corrcoef(gammas[names[i]], gammas[names[j]])[0,1]
            print(f"    {names[i]:8s} vs {names[j]:8s}: r(C-A)={rC:+.3f}, r(gamma)={rg:+.3f}")
