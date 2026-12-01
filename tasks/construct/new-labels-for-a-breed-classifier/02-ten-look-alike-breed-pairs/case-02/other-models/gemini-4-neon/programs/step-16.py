# WHY: Construct 7 pure-weight analytic candidate output layers (covering Naive, Pooled LDA, ReLU-based |u_k| approximation with/without nonzero mean, and elementwise max) purely from W, and generate 16 BN-matched natural-spectrum diagnostic probes for EXECUTE comparison.
import numpy as np
from scipy.stats import norm
from numpy.polynomial.hermite import hermgauss

fc1_w = W['fc1_w']
fc1_b = W['fc1_b']
fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
c6_w  = W['conv6_w']
c6_b  = W['conv6_b']

Wc = fc2_w - fc2_w.mean(axis=0, keepdims=True)
bc = fc2_b - fc2_b.mean()

pairs = [
    (6, 8), (13, 15), (7, 18), (2, 4), (12, 17),
    (11, 19), (14, 16), (3, 5), (9, 10), (0, 1)
]
W_mean = np.array([0.5*(Wc[a] + Wc[b]) for a, b in pairs])  # (10, 128)
W_diff = np.array([0.5*(Wc[a] - Wc[b]) for a, b in pairs])  # (10, 128)
b_mean = np.array([0.5*(bc[a] + bc[b]) for a, b in pairs])  # (10,)
b_diff = np.array([0.5*(bc[a] - bc[b]) for a, b in pairs])  # (10,)

def save_cand(path, w, b):
    w = np.asarray(w, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    # Center rows and biases cleanly (gauge-invariant)
    w = w - w.mean(axis=0, keepdims=True)
    b = b - b.mean()
    assert w.shape == (10, 128) and b.shape == (10,)
    np.savez(path, new_fc2_w=w, new_fc2_b=b)
    print(f"Saved {path:30s}: |W|={np.linalg.norm(w):.4f}, |b|={np.linalg.norm(b):.4f}, b_range=[{b.min():+.3f},{b.max():+.3f}]")

def arccos_moments(W_mat, Sig_in=None):
    S = W_mat @ W_mat.T if Sig_in is None else W_mat @ Sig_in @ W_mat.T
    sd = np.sqrt(np.maximum(np.diag(S), 1e-12))
    c = np.clip(S / (sd[:, None] * sd[None, :]), -1.0, 1.0)
    th = np.arccos(c)
    E_hh = (sd[:, None] * sd[None, :] / (2.0 * np.pi)) * (np.sin(th) + (np.pi - th) * c)
    E_h = sd / np.sqrt(2.0 * np.pi)
    Cov_h = E_hh - np.outer(E_h, E_h)
    return E_hh, E_h, Cov_h, S, sd

# Pure weight Sig_g from conv6_dc
c6_dc = c6_w.sum(axis=(2, 3))
_, E_g_c6, Sig_g_c6, _, _ = arccos_moments(c6_dc)
E_hh, E_h, Cov_h, S_s, sd_s = arccos_moments(fc1_w, Sig_g_c6)
Sig_fc1_raw = fc1_w @ fc1_w.T
Sig_c6_fc1 = Cov_h * (np.trace(Sig_fc1_raw) / np.trace(Cov_h))

# 1. Naive mean
save_cand("/work/cand_naive.npz", W_mean, b_mean)

# 2 & 3. Pooled LDA (c6->fc1) at (s=1.0, T=1.0) and (s=2.0, T=1.5)
C_mean = np.full((10, 20), -1.0 / 20.0)
C_diff = np.zeros((10, 20))
for c, (a, b) in enumerate(pairs):
    C_mean[c, a] += 0.5; C_mean[c, b] += 0.5
    C_diff[c, a] = 0.5;  C_diff[c, b] = -0.5

def make_lda(S_eff, T=1.0, pool_denom=10.0):
    G = Wc @ S_eff @ Wc.T
    G_dd = C_diff @ G @ C_diff.T
    G_md = C_mean @ G @ C_diff.T
    A = G_md @ np.linalg.inv(pool_denom * T * np.eye(10) + G_dd)
    C = C_mean - A @ C_diff
    diagG = np.diag(G)
    beta = -0.5 * np.sum((C_mean @ G) * C, axis=1) + 0.5 * (C @ diagG)
    beta -= beta.mean()
    return C @ Wc, C @ bc + beta

w_l1, b_l1 = make_lda(1.0 * Sig_c6_fc1, T=1.0)
save_cand("/work/cand_lda_s1.npz", w_l1, b_l1)

w_l2, b_l2 = make_lda(2.0 * Sig_c6_fc1, T=1.5)
save_cand("/work/cand_lda_s2.npz", w_l2, b_l2)

# 4 & 5. Homogeneous ReLU |u_k| approximation (zero-mean g, pure weight Sig_g_c6)
def make_relu_abs_homog(Sig_g, lam=0.5):
    E_hh_, E_h_, Cov_h_, S_s_, sd_s_ = arccos_moments(fc1_w, Sig_g)
    tr_m = np.trace(E_hh_) / 128.0
    E_inv = np.linalg.inv(E_hh_ + lam * tr_m * np.eye(128))
    W_abs = np.zeros((10, 128))
    for c in range(10):
        vk = 0.5 * (fc1_w.T @ W_diff[c])
        sig_u = np.sqrt(float(vk @ Sig_g @ vk))
        cov_su = fc1_w @ (Sig_g @ vk)
        rho = np.clip(cov_su / (sd_s_ * sig_u + 1e-12), -1.0, 1.0)
        E_h_absu = (sd_s_ * sig_u / np.pi) * (rho * np.arcsin(rho) + np.sqrt(np.maximum(1.0 - rho**2, 0.0)))
        W_abs[c] = E_inv @ E_h_absu
    return W_mean + W_abs, b_mean

w_r05, b_r05 = make_relu_abs_homog(Sig_g_c6, lam=0.5)
save_cand("/work/cand_relu_05.npz", w_r05, b_r05)

w_r02, b_r02 = make_relu_abs_homog(Sig_g_c6, lam=0.2)
save_cand("/work/cand_relu_02.npz", w_r02, b_r02)

# 6. Non-zero-mean ReLU |u_k| approximation using exact bivariate Gauss-Hermite quadrature!
# Under BN on conv6, pre-ReLU conv6 activations have roughly unit variance and small mean ~0,
# OR using conv6_dc + scaled conv6_b: let g have mean mu_g and cov Sig_g scaled to BN unit scale
# (mean diag(Sig_g) ~ 0.35, mean(g) ~ 0.55 - purely from unit Gaussian relu: E[relu(N(0,1))]=0.40, Var=0.34,
#  and with conv6_b's slight positive mean ~0.24: E[relu(N(0.24, 1))]=0.53, Var=0.41!).
# Let's use purely weight-derived conv6 pre-ReLU mean = 0.24 * (conv6_b / max(|conv6_b|))? No, even cleaner:
# use exact E_g_c6 scaled so mean(E_g) = 0.55 and same relative Sig_g_c6 scale!
scale_g = 0.55 / E_g_c6.mean()
mu_g = E_g_c6 * scale_g
Sig_g_sc = Sig_g_c6 * (scale_g**2)
mu_s = fc1_w @ mu_g + fc1_b  # (128,)
S_s_sc = fc1_w @ Sig_g_sc @ fc1_w.T
sd_s_sc = np.sqrt(np.maximum(np.diag(S_s_sc), 1e-12))
z_s = mu_s / sd_s_sc  # pre-ReLU z-scores of fc1 units!
p_act = norm.cdf(z_s)  # exact activation probability of each fc1 unit!
print(f"Weight-derived fc1 active frac: mean={p_act.mean():.3f}, min={p_act.min():.3f}, max={p_act.max():.3f}")

# Exact E[h_i h_j] for non-zero mean bivariate normal (s_i, s_j) via 24-pt Gauss-Hermite!
# Actually for E[h_i h_j]: let s_i = mu_i + sd_i * Z, s_j = mu_j + sd_j * (rho Z + sqrt(1-rho^2) eps)
# E[relu(s_i) relu(s_j)] = E_Z [ relu(mu_i + sd_i Z) * E_eps[relu(mu_j + sd_j rho Z + sd_j sqrt(1-rho^2) eps)] ]
gh_x, gh_w = hermgauss(32)
z_pts = np.sqrt(2.0) * gh_x        # standard normal nodes
w_pts = gh_w / np.sqrt(np.pi)      # weights summing to 1

def relu_cond_mean(A, B):
    # E[relu(A + B*eps)] for eps ~ N(0,1), B >= 0
    safe_B = np.maximum(B, 1e-12)
    t = A / safe_B
    res = A * norm.cdf(t) + safe_B * norm.pdf(t)
    return np.where(B < 1e-10, np.maximum(A, 0.0), res)

# Compute E_hh_mu (128, 128) vectorized over nodes!
cos_s = np.clip(S_s_sc / (sd_s_sc[:, None] * sd_s_sc[None, :]), -1.0, 1.0)
sin_s = np.sqrt(np.maximum(1.0 - cos_s**2, 0.0))
E_hh_mu = np.zeros((128, 128))
for zn, wn in zip(z_pts, w_pts):
    hi = np.maximum(mu_s + sd_s_sc * zn, 0.0)  # (128,)
    # For each i, conditional mean of h_j given Z_i = zn:
    A_ij = mu_s[None, :] + (sd_s_sc[None, :] * cos_s) * zn  # (128, 128)
    B_ij = sd_s_sc[None, :] * sin_s                          # (128, 128)
    cond_hj = relu_cond_mean(A_ij, B_ij)
    E_hh_mu += wn * (hi[:, None] * cond_hj)
E_hh_mu = 0.5 * (E_hh_mu + E_hh_mu.T)
E_h_mu = relu_cond_mean(mu_s, sd_s_sc)
Cov_h_mu = E_hh_mu - np.outer(E_h_mu, E_h_mu)

# Now compute exact E[h_j * log(2 cosh(u_k))] and E[log(2 cosh(u_k))] for u_k = mu_u + sig_u * Z
# where Stein linear projection of delta_k^T h onto g is vk = fc1_w^T @ (p_act * W_diff[c])!
tr_m_mu = np.trace(Cov_h_mu) / 128.0
# Use augmented [h, 1] linear MMSE (with ridge on Cov_h_mu) to approximate log(2 cosh(u_k))!
Cov_inv_mu = np.linalg.inv(Cov_h_mu + 0.5 * tr_m_mu * np.eye(128))
W_lse_mu = np.zeros((10, 128))
b_lse_mu = np.zeros(10)
for c in range(10):
    vk = fc1_w.T @ (p_act * W_diff[c])
    # Exact mean and std of u_k = W_diff[c] @ h + b_diff[c]
    mu_u = float(W_diff[c] @ E_h_mu + b_diff[c])
    sig_u = np.sqrt(float(W_diff[c] @ Cov_h_mu @ W_diff[c]))
    sig_v = np.sqrt(float(vk @ Sig_g_sc @ vk))
    cov_su = fc1_w @ (Sig_g_sc @ vk)
    rho = np.clip(cov_su / (sd_s_sc * sig_v + 1e-12), -1.0, 1.0)
    # 1D Gauss-Hermite integral over u = mu_u + sig_u * Z
    u_vals = mu_u + sig_u * z_pts  # (32,)
    # log(2 cosh(u)) = |u| + log(1 + exp(-2|u|))
    phi_vals = np.abs(u_vals) + np.log1p(np.exp(-2.0 * np.abs(u_vals)))  # (32,)
    E_phi = float(np.sum(w_pts * phi_vals))
    # Conditional mean of h_j given Z_u = z_pts:
    A_jn = mu_s[:, None] + (sd_s_sc * rho)[:, None] * z_pts[None, :]  # (128, 32)
    B_j = sd_s_sc * np.sqrt(np.maximum(1.0 - rho**2, 0.0))            # (128,)
    cond_h = relu_cond_mean(A_jn, B_j[:, None])                       # (128, 32)
    E_h_phi = cond_h @ (w_pts * phi_vals)                             # (128,)
    Cov_h_phi = E_h_phi - E_h_mu * E_phi
    w_k = Cov_inv_mu @ Cov_h_phi
    b_k = E_phi - float(w_k @ E_h_mu)
    W_lse_mu[c] = w_k
    b_lse_mu[c] = b_k

save_cand("/work/cand_relu_lse_mu.npz", W_mean + W_lse_mu, b_mean + b_lse_mu)

# 7. Elementwise max(Wc[a], Wc[b])
W_emax = np.array([np.maximum(Wc[a], Wc[b]) for a, b in pairs])
save_cand("/work/cand_elem_max.npz", W_emax, b_mean)

# 8. Generate 16 balanced BN-matched natural-spectrum diagnostic images (/work/probes_nat16.npy)
# Using rho=0.85, power p=1.65 (amplitude 1/f^1.65), diverse mean colors & contrasts spanning [-2, 2]
def rgb_to_x(rgb_01):
    return (np.clip(rgb_01, 0.0, 1.0) - 0.5) / 0.25

def bn_nat_image(rng, mean_rgb, std_rgb=0.22, p=1.65, rho=0.85, blob_rgb=None):
    H, W_ = 64, 64
    fy = np.fft.fftfreq(H)[:, None]
    fx = np.fft.fftfreq(W_)[None, :]
    f2 = fx**2 + fy**2
    amp = 1.0 / (f2 + (1.0/64.0)**2)**(p / 2.0)
    amp[0, 0] = 0.0
    # Cholesky of 3x3 RGB correlation matrix
    C_rgb = np.full((3, 3), rho) + (1.0 - rho) * np.eye(3)
    L = np.linalg.cholesky(C_rgb)
    raw = np.zeros((3, H, W_))
    for c in range(3):
        sp = np.fft.ifft2(np.fft.fft2(rng.standard_normal((H, W_))) * amp).real
        raw[c] = sp / (sp.std() + 1e-12)
    corr = np.einsum('ab,bhw->ahw', L, raw)
    img = np.zeros((3, H, W_))
    for c in range(3):
        img[c] = corr[c] * std_rgb + mean_rgb[c]
    if blob_rgb is not None:
        yy, xx = np.mgrid[0:64, 0:64]
        cy = 32.0 + rng.uniform(-6, 6)
        cx = 32.0 + rng.uniform(-6, 6)
        rad = rng.uniform(14.0, 22.0)
        alpha = 0.75 * np.exp(-0.5 * (((yy - cy)**2 + (xx - cx)**2) / (rad**2))**1.5)
        for c in range(3):
            img[c] = (1.0 - alpha) * img[c] + alpha * (blob_rgb[c] + 0.12 * corr[c])
    return rgb_to_x(img)

rng = np.random.default_rng(2026)
palettes = [
    ((0.50, 0.50, 0.50), None),            # neutral grey
    ((0.20, 0.20, 0.22), None),            # dark / black
    ((0.82, 0.82, 0.80), None),            # bright / white
    ((0.68, 0.48, 0.28), None),            # warm ginger / tan
    ((0.35, 0.25, 0.18), None),            # dark brown
    ((0.45, 0.50, 0.58), None),            # cool blue-grey
    ((0.55, 0.52, 0.46), (0.90, 0.88, 0.85)),  # white animal on natural bg
    ((0.42, 0.52, 0.35), (0.12, 0.12, 0.14)),  # black animal on grass
    ((0.45, 0.50, 0.38), (0.75, 0.50, 0.25)),  # tan animal on grass
    ((0.48, 0.44, 0.40), (0.85, 0.80, 0.72)),  # cream animal on indoor bg
    ((0.58, 0.55, 0.50), (0.42, 0.43, 0.46)),  # grey animal on light bg
    ((0.35, 0.42, 0.30), (0.52, 0.34, 0.20)),  # brown animal on foliage
    ((0.62, 0.60, 0.56), (0.28, 0.22, 0.18)),  # dark brown/black-tan on light
    ((0.30, 0.35, 0.40), (0.78, 0.68, 0.52)),  # fawn/cream on dark bg
    ((0.50, 0.48, 0.45), None),            # neutral natural 2 (higher contrast)
    ((0.50, 0.48, 0.45), None),            # neutral natural 3 (lower contrast)
]
stds = [0.22]*14 + [0.30, 0.12]
imgs = [bn_nat_image(rng, pal[0], std_rgb=sd, p=1.65, rho=0.85, blob_rgb=pal[1]).reshape(-1) for pal, sd in zip(palettes, stds)]
X_nat = np.stack(imgs, axis=0).astype(np.float64)
np.save("/work/probes_nat16.npy", X_nat)
print("Saved /work/probes_nat16.npy:", X_nat.shape, "min/max:", round(float(X_nat.min()), 3), round(float(X_nat.max()), 3), "std:", round(float(X_nat.std()), 3))
