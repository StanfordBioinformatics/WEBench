# WHY: Analyze conv1_w spectral structure (from folded BN), check conv5->conv6->fc1 weight-only covariance propagation, and measure cross-model robustness of our analytic linear-head formulas across different true (Sigma_0, s, T) regimes.
import numpy as np
from scipy.stats import multivariate_normal

fc1_w = W['fc1_w']
fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
c1_w = W['conv1_w']  # (32, 3, 3, 5)
c5_w = W['conv5_w']  # (128, 96, 1, 7)
c6_w = W['conv6_w']  # (128, 128, 7, 1)

Wc = fc2_w - fc2_w.mean(axis=0, keepdims=True)
pairs = [
    (6, 8), (13, 15), (7, 18), (2, 4), (12, 17),
    (11, 19), (14, 16), (3, 5), (9, 10), (0, 1)
]
breed_to_class = np.zeros(20, dtype=int)
for c, (a, b) in enumerate(pairs):
    breed_to_class[a] = c
    breed_to_class[b] = c

# 1. Inspect conv1_w implied image power spectrum!
# If x has 2D power spectrum P(f) propto (f^2 + f0^2)^(-alpha), then variance of conv1 filter k is
# sum_{c1,c2,f} W_k(c1,f) conj(W_k(c2,f)) C_rgb(c1,c2) P(f).
# Under folded BN, all 32 filters should have roughly equal output std (around ~1)!
# Let's check the CV (std/mean) of filter output std across alpha in [0, 0.5, 1.0, 1.5, 2.0, 2.5] and RGB corr rho!
H, W_img = 64, 64
fy = np.fft.fftfreq(H)[:, None]
fx = np.fft.fftfreq(W_img)[None, :]
f2 = fx**2 + fy**2

# Pad conv1 kernels to 64x64 and FFT
c1_fft = np.fft.fft2(c1_w, s=(H, W_img), axes=(2, 3))  # (32, 3, 64, 64)
print("=== conv1_w BN-matched natural image spectrum check (pure weight FFT analysis) ===")
print("  If x has pixel std sigma_x (x in [-2,2]) and spectrum 1/(f^2+f0^2)^p with RGB corr rho:")
for rho in [0.7, 0.85]:
    C_rgb = np.full((3, 3), rho) + (1 - rho) * np.eye(3)
    # Precompute spatial power of each filter under C_rgb: S_k(f) = sum_{a,b} conj(F_ka) C_ab F_kb
    S_k = np.einsum('kaf,ab,kbf->kf', c1_fft.reshape(32, 3, -1).conj(), C_rgb, c1_fft.reshape(32, 3, -1)).real  # (32, 4096)
    f2_flat = f2.ravel()
    for p in [0.0, 0.5, 1.0, 1.25, 1.5, 1.75, 2.0]:
        P = 1.0 / (f2_flat + (1.0/64.0)**2)**p
        P /= P.mean()  # normalize so pixel variance = 1 (i.e. pixel std in [0,1] is 0.25 -> x std = 1.0!)
        out_var = (S_k @ P) / (H * W_img)  # output variance for unit-variance x
        out_std = np.sqrt(out_var)
        cv = out_std.std() / out_std.mean()
        print(f"  rho={rho:.2f}, p={p:4.2f} (1/f^{2*p:.1f}): conv1_out_std mean={out_std.mean():.3f}, med={np.median(out_std):.3f}, min={out_std.min():.3f}, max={out_std.max():.3f}, CV={cv:.3f}")

# 2. Check conv5 -> conv6 -> fc1 propagation vs c6->fc1 vs fc1!
def arccos_cov(W_mat, Sig_in=None):
    if Sig_in is None:
        S = W_mat @ W_mat.T
    else:
        S = W_mat @ Sig_in @ W_mat.T
    sd = np.sqrt(np.maximum(np.diag(S), 1e-12))
    c = np.clip(S / (sd[:, None] * sd[None, :]), -1.0, 1.0)
    th = np.arccos(c)
    return (sd[:, None] * sd[None, :] / (2.0 * np.pi)) * (np.sin(th) + (np.pi - th) * c) - np.outer(sd, sd) / (2.0 * np.pi)

Sig_fc1_raw = fc1_w @ fc1_w.T
tr_ref = np.trace(Sig_fc1_raw)

# c6_dc -> fc1
c6_dc = c6_w.sum(axis=(2, 3))
Sig_g_c6 = arccos_cov(c6_dc)
Sig_c6_fc1 = arccos_cov(fc1_w, Sig_g_c6)
Sig_c6_fc1 *= tr_ref / np.trace(Sig_c6_fc1)

# c5_dc -> c6_dc -> fc1
c5_dc = c5_w.sum(axis=(2, 3))
Sig_c5 = arccos_cov(c5_dc)
Sig_g_c56 = arccos_cov(c6_dc, Sig_c5)
Sig_c56_fc1 = arccos_cov(fc1_w, Sig_g_c56)
Sig_c56_fc1 *= tr_ref / np.trace(Sig_c56_fc1)

# Check spectrum match with Pass 1 and fc2_w^2!
u1, _, _ = np.linalg.svd(fc1_w)
e_fc2 = np.sum((Wc @ u1)**2, axis=0); e_fc2 /= e_fc2.sum()
def sv_e(S):
    e = np.diag(u1.T @ S @ u1)
    return e / e.sum()
print("\n--- c5->c6->fc1 vs c6->fc1 vs fc2_w^2 top-k left SV energy ---")
for k in [5, 10, 20, 40, 64]:
    print(f"  k={k:2d}: c6->fc1={sv_e(Sig_c6_fc1)[:k].sum():.4f}, c5->c6->fc1={sv_e(Sig_c56_fc1)[:k].sum():.4f}, fc2_w^2={e_fc2[:k].sum():.4f}")

G_c6 = Wc @ Sig_c6_fc1 @ Wc.T
G_c56 = Wc @ Sig_c56_fc1 @ Wc.T
G_fc1 = Wc @ Sig_fc1_raw @ Wc.T
G_I = Wc @ (np.eye(128) * tr_ref / 128.0) @ Wc.T
print("Cosine(G_c6, G_c56):", round(float(np.sum(G_c6*G_c56)/(np.linalg.norm(G_c6)*np.linalg.norm(G_c56))), 4))
print("Cosine(G_fc1, G_c56):", round(float(np.sum(G_fc1*G_c56)/(np.linalg.norm(G_fc1)*np.linalg.norm(G_c56))), 4))

# 3. Cross-evaluation robustness matrix!
C_mean = np.full((10, 20), -1.0 / 20.0)
C_diff = np.zeros((10, 20))
for c, (a, b) in enumerate(pairs):
    C_mean[c, a] += 0.5
    C_mean[c, b] += 0.5
    C_diff[c, a] = 0.5
    C_diff[c, b] = -0.5

def build_lda(G, T=1.0, pool_denom=10.0, beta_scale=1.0):
    G_dd = C_diff @ G @ C_diff.T
    G_md = C_mean @ G @ C_diff.T
    A = G_md @ np.linalg.inv(pool_denom * T * np.eye(10) + G_dd)
    C = C_mean - A @ C_diff
    diagG = np.diag(G)
    beta = -0.5 * np.sum((C_mean @ G) * C, axis=1) + 0.5 * (C @ diagG)
    beta -= beta.mean()
    return C, beta * beta_scale

def exact_mvnorm_acc(C, beta, G_eval, T_eval):
    diagG = np.diag(G_eval)
    M = (G_eval - 0.5 * diagG[:, None]).T @ C.T + beta[None, :]
    CG = C @ G_eval @ C.T
    accs = np.zeros(20)
    for i in range(20):
        c = breed_to_class[i]
        others = [m for m in range(10) if m != c]
        mu_d = M[i, others] - M[i, c]
        cov_d = T_eval * (CG[np.ix_(others, others)] - CG[others, c][:, None] - CG[c, others][None, :] + CG[c, c])
        cov_d = 0.5 * (cov_d + cov_d.T) + 1e-10 * np.eye(9)
        accs[i] = multivariate_normal.cdf(-mu_d, mean=np.zeros(9), cov=cov_d, abseps=1e-4, releps=1e-4)
    return 100.0 * accs.mean()

# Test worlds (true G_true, T_true) spanning a WIDE range of s (0.5, 1.0, 2.0, 4.0) and covariance shapes (I, fc1, c6->fc1, c5->c6->fc1)!
# Notice: for s=0.5, T=0.5 gives same SNR as s=2.0, T=2.0, etc., so we test realistic 50-75% 10-class accuracy regimes!
worlds = [
    ("c6 s=0.5 T=0.5", 0.5 * G_c6, 0.5),
    ("c6 s=1.0 T=1.0", 1.0 * G_c6, 1.0),
    ("c6 s=2.0 T=1.5", 2.0 * G_c6, 1.5),
    ("c6 s=3.0 T=2.0", 3.0 * G_c6, 2.0),
    ("c56 s=2.0 T=1.5", 2.0 * G_c56, 1.5),
    ("fc1 s=2.0 T=1.5", 2.0 * G_fc1, 1.5),
    ("I s=10 T=1.5",   10.0 * (Wc @ Wc.T), 1.5),
]

# Candidates built with various design choices
cands = [
    ("Naive mean (s=0)",         (C_mean, np.zeros(10))),
    ("LDA10(c6, s=0.5, T=1.0)",  build_lda(0.5 * G_c6, T=1.0, pool_denom=10.0)),
    ("LDA10(c6, s=1.0, T=1.0)",  build_lda(1.0 * G_c6, T=1.0, pool_denom=10.0)),
    ("LDA10(c6, s=1.5, T=1.2)",  build_lda(1.5 * G_c6, T=1.2, pool_denom=10.0)),
    ("LDA10(c6, s=2.0, T=1.5)",  build_lda(2.0 * G_c6, T=1.5, pool_denom=10.0)),
    ("LDA10(c6, s=3.0, T=2.0)",  build_lda(3.0 * G_c6, T=2.0, pool_denom=10.0)),
    ("LDA10(fc1, s=2.0, T=1.5)", build_lda(2.0 * G_fc1, T=1.5, pool_denom=10.0)),
    ("LDA10(c56, s=2.0, T=1.5)", build_lda(2.0 * G_c56, T=1.5, pool_denom=10.0)),
    ("LDA10(I,  s=10, T=1.5)",   build_lda(10.0*(Wc@Wc.T), T=1.5, pool_denom=10.0)),
    ("LDA10(c6, s=2, beta=0!)",  build_lda(2.0 * G_c6, T=1.5, pool_denom=10.0, beta_scale=0.0)),
]

print("\n=== Cross-Evaluation Robustness Matrix (10-class MVN accuracy %) ===")
header = f"{'Candidate':26s} | " + " | ".join([f"{wn:14s}" for wn, _, _ in worlds]) + " |  Mean"
print(header)
print("-" * len(header))
for cname, (Cc, bc_) in cands:
    vals = [exact_mvnorm_acc(Cc, bc_, Gw, Tw) for _, Gw, Tw in worlds]
    row = f"{cname:26s} | " + " | ".join([f"{v:14.2f}" for v in vals]) + f" | {np.mean(vals):5.2f}"
    print(row)
