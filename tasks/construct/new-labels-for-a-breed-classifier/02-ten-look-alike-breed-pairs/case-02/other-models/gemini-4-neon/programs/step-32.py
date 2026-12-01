# WHY: Construct and audit refined pure-weight ReLU logsumexp candidates (Symmetrized unimodal, Unified 20-Breed Mixture, and Class-Focused 20-Breed Mixture) using exact Gauss-Hermite bivariate normal integrals purely from weights W.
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
breeds = [
    "0 Abyssinian", "1 Bengal", "2 Birman", "3 Bombay", "4 Ragdoll",
    "5 Russian Blue", "6 AmerBulldog", "7 PitBull",
    "8 Boxer", "9 CockerSpan", "10 EngSetter", "11 Havanese",
    "12 Keeshond", "13 Leonberger", "14 MinPin", "15 Newfoundl",
    "16 Pug", "17 Samoyed", "18 StaffBull", "19 Yorkie"
]
W_mean = np.array([0.5*(Wc[a] + Wc[b]) for a, b in pairs])
W_diff = np.array([0.5*(Wc[a] - Wc[b]) for a, b in pairs])
b_mean = np.array([0.5*(bc[a] + bc[b]) for a, b in pairs])
b_diff = np.array([0.5*(bc[a] - bc[b]) for a, b in pairs])

# Gauss-Hermite nodes/weights for standard normal
gh_x, gh_w = hermgauss(28)
z_pts = np.sqrt(2.0) * gh_x
w_pts = gh_w / np.sqrt(np.pi)

def rcm(A, B):
    sB = np.maximum(B, 1e-12)
    t = A / sB
    return np.where(B < 1e-10, np.maximum(A, 0.0), A * norm.cdf(t) + sB * norm.pdf(t))

def relu_moments_gaussian(mu_s, S_s):
    # Exact E[h], E[h h^T], Cov[h] for h = relu(s), s ~ N(mu_s, S_s)
    sd = np.sqrt(np.maximum(np.diag(S_s), 1e-12))
    cos_s = np.clip(S_s / (sd[:, None] * sd[None, :]), -1.0, 1.0)
    sin_s = np.sqrt(np.maximum(1.0 - cos_s**2, 0.0))
    E_hh = np.zeros_like(S_s)
    for zn, wn in zip(z_pts, w_pts):
        hi = np.maximum(mu_s + sd * zn, 0.0)
        A_ij = mu_s[None, :] + (sd[None, :] * cos_s) * zn
        B_ij = sd[None, :] * sin_s
        E_hh += wn * (hi[:, None] * rcm(A_ij, B_ij))
    E_hh = 0.5 * (E_hh + E_hh.T)
    E_h = rcm(mu_s, sd)
    return E_h, E_hh, E_hh - np.outer(E_h, E_h), sd

def phi_T(u, T=1.0):
    au = np.abs(u)
    return au + T * np.log1p(np.exp(-2.0 * au / T))

def save_cand(path, w, b):
    w = np.asarray(w, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    w = w - w.mean(axis=0, keepdims=True)
    b = b - b.mean()
    np.savez(path, new_fc2_w=w, new_fc2_b=b)
    return w, b

# Pure-weight base trunk moments from conv6_dc (BN scale: mean(g) = 0.52, matching E[relu(N(0.24, 1))]=0.53!)
c6_dc = c6_w.sum(axis=(2, 3))
S6 = c6_dc @ c6_dc.T
sd6 = np.sqrt(np.maximum(np.diag(S6), 1e-12))
cos6 = np.clip(S6 / (sd6[:, None] * sd6[None, :]), -1.0, 1.0)
th6 = np.arccos(cos6)
E_gg_raw = (sd6[:, None] * sd6[None, :] / (2.0 * np.pi)) * (np.sin(th6) + (np.pi - th6) * cos6)
E_g_raw = sd6 / np.sqrt(2.0 * np.pi)
Sig_g_raw = E_gg_raw - np.outer(E_g_raw, E_g_raw)

scale_g = 0.55 / E_g_raw.mean()
mu_g0 = E_g_raw * scale_g
Sig_g0 = Sig_g_raw * (scale_g**2)  # mean diag ~ 0.25-0.30 (BN within-class trunk scale!)
print(f"Base pure-weight trunk stats: |mu_g0|={np.linalg.norm(mu_g0):.3f}, mean(mu_g0)={mu_g0.mean():.3f}, tr(Sig_g0)={np.trace(Sig_g0):.3f}")

# Base fc1 moments at mu_g0, Sig_g0
mu_s0 = fc1_w @ mu_g0 + fc1_b
S_s0  = fc1_w @ Sig_g0 @ fc1_w.T
E_h0, E_hh0, Cov_h0, sd_s0 = relu_moments_gaussian(mu_s0, S_s0)
p_act0 = norm.cdf(mu_s0 / sd_s0)
print(f"Base pure-weight fc1 stats: |E_h0|={np.linalg.norm(E_h0):.3f}, tr(Cov_h0)={np.trace(Cov_h0):.3f}, mean(p_act)={p_act0.mean():.3f}")

# --- Variant 1: Symmetrized Unimodal (mu_u = 0) ---
def build_sym_unimodal(lam=0.5, T=1.0, sig_u_mult=1.0):
    tr_m = np.trace(Cov_h0) / 128.0
    Cov_inv = np.linalg.inv(Cov_h0 + lam * tr_m * np.eye(128))
    W_phi = np.zeros((10, 128))
    b_phi = np.zeros(10)
    for c in range(10):
        vk = fc1_w.T @ (p_act0 * W_diff[c])
        sig_u = sig_u_mult * np.sqrt(float(W_diff[c] @ Cov_h0 @ W_diff[c]))
        sig_v = np.sqrt(float(vk @ Sig_g0 @ vk))
        rho = np.clip((fc1_w @ (Sig_g0 @ vk)) / (sd_s0 * sig_v + 1e-12), -1.0, 1.0)
        # SYMMETRIC mu_u = 0!
        u_vals = sig_u * z_pts
        p_vals = phi_T(u_vals, T=T)
        E_p = float(np.sum(w_pts * p_vals))
        A_jn = mu_s0[:, None] + (sd_s0 * rho)[:, None] * z_pts[None, :]
        B_j = sd_s0 * np.sqrt(np.maximum(1.0 - rho**2, 0.0))
        E_hp = rcm(A_jn, B_j[:, None]) @ (w_pts * p_vals)
        Cov_hp = E_hp - E_h0 * E_p
        w_k = Cov_inv @ Cov_hp
        W_phi[c] = w_k
        b_phi[c] = E_p - float(w_k @ E_h0)
    return W_mean + W_phi, b_mean + b_phi

# --- Variant 2 & 3: Unified 20-Breed Mixture in g-space! ---
# For each breed i=0..19: g | i ~ N(mu_g0 + gamma * Sig_g0 @ v_i, Sig_g_w)
# Choose gamma cleanly so that on breed i, the mean logit of breed i above mean(logits) is realistic (~3.5-4.5 logits)!
# Check what gamma gives realistic breed separation purely from weights:
V_breeds = (p_act0[None, :] * Wc) @ fc1_w  # (20, 128): Stein g-direction for each breed i!
# Wait: check E[z_i(h) - mean(z) | breed i] for a given gamma!
# Let Sig_g_w = Sig_g0 (within-breed covariance). Let's check mean self-logit for gamma in [0.5, 1.0, 1.5, 2.0]!
for gamma in [0.5, 1.0, 1.5, 2.0]:
    d_mu_s = (V_breeds @ Sig_g0 @ fc1_w.T) * gamma  # (20, 128) shift in mu_s per breed!
    self_z = []
    pair_u = []
    for i in range(20):
        mu_si = mu_s0 + d_mu_s[i]
        eh_i = rcm(mu_si, sd_s0)
        z_i = Wc @ eh_i + bc
        self_z.append(z_i[i])
    for k, (a, b) in enumerate(pairs):
        eh_a = rcm(mu_s0 + d_mu_s[a], sd_s0)
        eh_b = rcm(mu_s0 + d_mu_s[b], sd_s0)
        ua = float(W_diff[k] @ eh_a + b_diff[k])
        ub = float(W_diff[k] @ eh_b + b_diff[k])
        pair_u.append((ua, ub))
    ua_m = np.mean([x[0] for x in pair_u])
    ub_m = np.mean([x[1] for x in pair_u])
    print(f"20-breed mixture gamma={gamma:.1f}: mean self-logit={np.mean(self_z):+.2f}, mean(u_a)={ua_m:+.2f}, mean(u_b)={ub_m:+.2f}, mean|u_own|={0.5*(np.mean(np.abs([x[0] for x in pair_u]))+np.mean(np.abs([x[1] for x in pair_u]))):.2f}")

# Precompute per-breed exact Gaussian moments at gamma=1.2 (self-logit ~+3.5..+4.5, realistic 20-breed classifier!)
def build_mix20(gamma=1.2, lam=0.5, T=1.0, own_weight=0.0):
    # own_weight=0.0 -> uniform 1/20 across all 20 breeds;
    # own_weight=0.5 -> 0.25 on breed a_k, 0.25 on breed b_k, 0.5/18 on each other breed!
    d_mu_s = (V_breeds @ Sig_g0 @ fc1_w.T) * gamma  # (20, 128)
    E_h_list = np.zeros((20, 128))
    E_hh_list = np.zeros((20, 128, 128))
    Cov_h_list = np.zeros((20, 128, 128))
    p_act_list = np.zeros((20, 128))
    for i in range(20):
        mu_si = mu_s0 + d_mu_s[i]
        eh, ehh, ch, _ = relu_moments_gaussian(mu_si, S_s0)
        E_h_list[i] = eh
        E_hh_list[i] = ehh
        Cov_h_list[i] = ch
        p_act_list[i] = norm.cdf(mu_si / sd_s0)

    W_phi = np.zeros((10, 128))
    b_phi = np.zeros(10)
    r2_list = []
    for k, (a, b) in enumerate(pairs):
        # Mixture weights pi_i for class k
        if own_weight <= 0.0:
            pi = np.full(20, 1.0 / 20.0)
        else:
            pi = np.full(20, (1.0 - own_weight) / 18.0)
            pi[a] = 0.5 * own_weight
            pi[b] = 0.5 * own_weight

        E_h_mix = np.tensordot(pi, E_h_list, axes=1)          # (128,)
        E_hh_mix = np.tensordot(pi, E_hh_list, axes=1)        # (128, 128)
        Cov_h_mix = E_hh_mix - np.outer(E_h_mix, E_h_mix)
        tr_m = np.trace(Cov_h_mix) / 128.0
        Cov_inv = np.linalg.inv(Cov_h_mix + lam * tr_m * np.eye(128))

        E_phi_mix = 0.0
        E_h_phi_mix = np.zeros(128)
        E_phi2_mix = 0.0
        for i in range(20):
            mu_si = mu_s0 + d_mu_s[i]
            # Exact breed-i moments of u_k = W_diff[k] @ h + b_diff[k]
            mu_u = float(W_diff[k] @ E_h_list[i] + b_diff[k])
            sig_u = np.sqrt(max(float(W_diff[k] @ Cov_h_list[i] @ W_diff[k]), 1e-12))
            vk = fc1_w.T @ (p_act_list[i] * W_diff[k])
            sig_v = np.sqrt(max(float(vk @ Sig_g0 @ vk), 1e-12))
            rho = np.clip((fc1_w @ (Sig_g0 @ vk)) / (sd_s0 * sig_v + 1e-12), -1.0, 1.0)

            u_vals = mu_u + sig_u * z_pts
            p_vals = phi_T(u_vals, T=T)
            E_p_i = float(np.sum(w_pts * p_vals))
            E_p2_i = float(np.sum(w_pts * (p_vals**2)))
            A_jn = mu_si[:, None] + (sd_s0 * rho)[:, None] * z_pts[None, :]
            B_j = sd_s0 * np.sqrt(np.maximum(1.0 - rho**2, 0.0))
            E_hp_i = rcm(A_jn, B_j[:, None]) @ (w_pts * p_vals)

            E_phi_mix += pi[i] * E_p_i
            E_phi2_mix += pi[i] * E_p2_i
            E_h_phi_mix += pi[i] * E_hp_i

        Cov_hp_mix = E_h_phi_mix - E_h_mix * E_phi_mix
        w_k = Cov_inv @ Cov_hp_mix
        b_k = E_phi_mix - float(w_k @ E_h_mix)
        W_phi[k] = w_k
        b_phi[k] = b_k
        var_p = max(E_phi2_mix - E_phi_mix**2, 1e-12)
        mse = float(w_k @ Cov_h_mix @ w_k) - 2.0 * float(w_k @ Cov_hp_mix) + var_p
        r2_list.append(1.0 - mse / var_p)

    return W_mean + W_phi, b_mean + b_phi, r2_list

# Build and save all new pure-weight candidates!
cands_to_build = [
    ("cand_relu_sym_05",       lambda: (*build_sym_unimodal(lam=0.5, T=1.0), None)),
    ("cand_relu_sym_02",       lambda: (*build_sym_unimodal(lam=0.2, T=1.0), None)),
    ("cand_relu_mix20_05",     lambda: build_mix20(gamma=1.2, lam=0.5, T=1.0, own_weight=0.0)),
    ("cand_relu_mix20_02",     lambda: build_mix20(gamma=1.2, lam=0.2, T=1.0, own_weight=0.0)),
    ("cand_relu_mix20_T15",    lambda: build_mix20(gamma=1.2, lam=0.3, T=1.5, own_weight=0.0)),
    ("cand_relu_mix20_imp",    lambda: build_mix20(gamma=1.2, lam=0.3, T=1.0, own_weight=0.4)),
]

print("\n=== Built & Audited New Pure-Weight Candidates ===")
for nm, fn in cands_to_build:
    w, b, r2l = fn()
    w, b = save_cand(f"/work/{nm}.npz", w, b)
    W_add = w - W_mean
    alphas = [float(W_add[k] @ W_diff[k]) / float(W_diff[k] @ W_diff[k]) for k in range(10)]
    r2_str = f"mix_R2={np.mean(r2l):.3f}" if r2l is not None else "sym_unimodal"
    print(f"  {nm:20s}: |W|={np.linalg.norm(w):.3f} |W_add|={np.linalg.norm(W_add):.3f} |b|={np.linalg.norm(b):.3f} b=[{b.min():+.2f},{b.max():+.2f}] | max|alpha|={np.max(np.abs(alphas)):.3f} (a6={alphas[6]:+.3f}, a7={alphas[7]:+.3f}) | {r2_str}")
