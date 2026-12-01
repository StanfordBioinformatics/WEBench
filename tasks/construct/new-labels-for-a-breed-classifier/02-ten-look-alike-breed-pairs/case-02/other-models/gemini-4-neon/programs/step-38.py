# WHY: Evaluate all pure-weight candidates in full 128D ReLU feature space using exact Gauss-Hermite breed means mu_h^(i) and within-breed covariances Sigma_h^(i) (plus exact 9D MVN orthant probabilities), and analyze sensitivity to spatial-pooling variance factor, ridge lambda, temperature T, and trunk covariance model.
import numpy as np
from scipy.stats import norm, multivariate_normal
from numpy.polynomial.hermite import hermgauss

fc1_w = W['fc1_w']
fc1_b = W['fc1_b']
fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
c6_w  = W['conv6_w']
c5_w  = W['conv5_w']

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
breed_to_class = np.zeros(20, dtype=int)
for c, (a, b) in enumerate(pairs):
    breed_to_class[a] = c
    breed_to_class[b] = c

W_mean = np.array([0.5*(Wc[a] + Wc[b]) for a, b in pairs])
W_diff = np.array([0.5*(Wc[a] - Wc[b]) for a, b in pairs])
b_mean = np.array([0.5*(bc[a] + bc[b]) for a, b in pairs])
b_diff = np.array([0.5*(bc[a] - bc[b]) for a, b in pairs])

gh_x, gh_w = hermgauss(24)
z_pts = np.sqrt(2.0) * gh_x
w_pts = gh_w / np.sqrt(np.pi)

def rcm(A, B):
    sB = np.maximum(B, 1e-12)
    t = A / sB
    return np.where(B < 1e-10, np.maximum(A, 0.0), A * norm.cdf(t) + sB * norm.pdf(t))

def relu_moments_gaussian(mu_s, S_s):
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

def make_trunk_model(rho_sp=1.0, use_c5=False, mean_g_target=0.55, alpha_pool=1.0):
    c6_m = c6_w[:, :, :, 0]  # (128, 128, 7)
    if use_c5:
        c5_dc = c5_w.sum(axis=(2, 3))
        S5 = c5_dc @ c5_dc.T
        sd5 = np.sqrt(np.maximum(np.diag(S5), 1e-12))
        c5c = np.clip(S5 / (sd5[:, None] * sd5[None, :]), -1.0, 1.0)
        th5 = np.arccos(c5c)
        C_in = (sd5[:, None]*sd5[None,:]/(2*np.pi))*(np.sin(th5)+(np.pi-th5)*c5c) - np.outer(sd5, sd5)/(2*np.pi)
    else:
        C_in = np.eye(128)
    idx = np.arange(7)
    R_sp = rho_sp ** np.abs(idx[:, None] - idx[None, :])
    T1 = np.einsum('oik,ij->ojk', c6_m, C_in)
    S6 = np.einsum('ojk,pjl,kl->op', T1, c6_m, R_sp)
    sd6 = np.sqrt(np.maximum(np.diag(S6), 1e-12))
    cos6 = np.clip(S6 / (sd6[:, None] * sd6[None, :]), -1.0, 1.0)
    th6 = np.arccos(cos6)
    E_g_raw = sd6 / np.sqrt(2.0 * np.pi)
    Sig_g_raw = (sd6[:, None]*sd6[None,:]/(2*np.pi))*(np.sin(th6)+(np.pi-th6)*cos6) - np.outer(E_g_raw, E_g_raw)
    sc = mean_g_target / E_g_raw.mean()
    mu_g0 = E_g_raw * sc
    Sig_g_w = Sig_g_raw * (sc**2) * alpha_pool
    return mu_g0, Sig_g_w

def make_breed_world(rho_sp=1.0, use_c5=False, alpha_pool=0.5, target_self_logit=5.0):
    # Construct 20-breed world in g-space with realistic spatial pooling alpha_pool and self-logit margin
    mu_g0, Sig_g_w = make_trunk_model(rho_sp=rho_sp, use_c5=use_c5, alpha_pool=alpha_pool)
    mu_s0 = fc1_w @ mu_g0 + fc1_b
    S_s0 = fc1_w @ Sig_g_w @ fc1_w.T
    sd_s0 = np.sqrt(np.maximum(np.diag(S_s0), 1e-12))
    p_act0 = norm.cdf(mu_s0 / sd_s0)
    V_breeds = (p_act0[None, :] * Wc) @ fc1_w  # (20, 128)
    # Find gamma so mean self-logit above mean is target_self_logit
    d_unit = V_breeds @ Sig_g_w @ fc1_w.T  # (20, 128)
    # Quick exact check at gamma=1
    eh_test = np.array([rcm(mu_s0 + d_unit[i], sd_s0) for i in range(20)])
    z_test = eh_test @ Wc.T + bc[None, :]
    mean_self_1 = np.mean([z_test[i, i] for i in range(20)])
    gamma = target_self_logit / max(mean_self_1, 1e-6)
    d_mu_s = d_unit * gamma

    mu_h = np.zeros((20, 128))
    Sig_h = np.zeros((20, 128, 128))
    for i in range(20):
        eh, _, ch, _ = relu_moments_gaussian(mu_s0 + d_mu_s[i], S_s0)
        mu_h[i] = eh
        Sig_h[i] = ch
    return mu_h, Sig_h, gamma

def eval_cand_128d(w, b, mu_h, Sig_h):
    accs = np.zeros(20)
    for i in range(20):
        c = breed_to_class[i]
        others = [m for m in range(10) if m != c]
        z_mean = w @ mu_h[i] + b
        mu_d = z_mean[others] - z_mean[c]
        W_diff_c = w[others] - w[c][None, :]  # (9, 128)
        cov_d = W_diff_c @ Sig_h[i] @ W_diff_c.T
        cov_d = 0.5 * (cov_d + cov_d.T) + 1e-9 * np.eye(9)
        accs[i] = multivariate_normal.cdf(-mu_d, mean=np.zeros(9), cov=cov_d, abseps=1e-4, releps=1e-4)
    return accs

# Also compute 128D Oracle LDA (ceiling for a linear classifier on this exact 20-breed 128D world!)
def oracle_lda_128d(mu_h, Sig_h):
    mu_cls = np.array([0.5*(mu_h[a] + mu_h[b]) for a, b in pairs])  # (10, 128)
    Sig_pool = Sig_h.mean(axis=0).copy()
    for c, (a, b) in enumerate(pairs):
        d = 0.5 * (mu_h[a] - mu_h[b])
        Sig_pool += 0.1 * np.outer(d, d)
    Sig_inv = np.linalg.inv(Sig_pool + 1e-4 * np.eye(128))
    W_o = mu_cls @ Sig_inv  # (10, 128)
    b_o = -0.5 * np.sum(mu_cls * W_o, axis=1)
    W_o -= W_o.mean(axis=0, keepdims=True)
    b_o -= b_o.mean()
    return W_o, b_o

# Create 3 distinct realistic 128D evaluation worlds!
worlds = [
    ("W1: c6_dc, pool=0.5, z=+5",   *make_breed_world(rho_sp=1.0, use_c5=False, alpha_pool=0.5, target_self_logit=5.0)[:2]),
    ("W2: c6_sp0.7, pool=0.4, z=+4", *make_breed_world(rho_sp=0.7, use_c5=False, alpha_pool=0.4, target_self_logit=4.0)[:2]),
    ("W3: c5->c6, pool=0.6, z=+6",  *make_breed_world(rho_sp=0.8, use_c5=True,  alpha_pool=0.6, target_self_logit=6.0)[:2]),
    ("W4: c6_dc, pool=1.0, z=+5",   *make_breed_world(rho_sp=1.0, use_c5=False, alpha_pool=1.0, target_self_logit=5.0)[:2]),
]

cand_files = [
    "cand_naive", "cand_lda_s1", "cand_lda_s2", "cand_elem_max",
    "cand_relu_05", "cand_relu_02", "cand_relu_lse_mu",
    "cand_relu_sym_05", "cand_relu_mix20_05", "cand_relu_mix20_02",
    "cand_relu_mix20_T15", "cand_relu_mix20_imp",
]

print("=== FULL 128D NONLINEAR RELU 20-BREED ACCURACY (%) ACROSS 4 WORLDS ===")
hdr = f"{'Candidate':22s} | " + " | ".join([f"{w[0]:24s}" for w in worlds]) + " |  Mean | MinW1"
print(hdr)
print("-" * len(hdr))
for nm in cand_files:
    c = np.load(f"/work/{nm}.npz")
    w, b = c["new_fc2_w"], c["new_fc2_b"]
    vals = []
    min_w1 = 0.0
    for idx, (_, mh, Sh) in enumerate(worlds):
        a = eval_cand_128d(w, b, mh, Sh)
        vals.append(100.0 * a.mean())
        if idx == 0:
            min_w1 = 100.0 * a.min()
    print(f"{nm:22s} | " + " | ".join([f"{v:24.2f}" for v in vals]) + f" | {np.mean(vals):5.2f} | {min_w1:5.1f}")

# Print 128D Oracle LDA (cheating with true world moments!) as theoretical reference!
or_vals = []
for idx, (_, mh, Sh) in enumerate(worlds):
    wo, bo = oracle_lda_128d(mh, Sh)
    a = eval_cand_128d(wo, bo, mh, Sh)
    or_vals.append(100.0 * a.mean())
print("-" * len(hdr))
print(f"{'[128D Oracle LDA]':22s} | " + " | ".join([f"{v:24.2f}" for v in or_vals]) + f" | {np.mean(or_vals):5.2f} |")
