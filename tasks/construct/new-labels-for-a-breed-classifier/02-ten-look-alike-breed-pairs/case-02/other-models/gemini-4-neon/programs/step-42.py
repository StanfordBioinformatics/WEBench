# WHY: Perform a pure weight-space sensitivity analysis of the Unified 20-Breed-Mixture ReLU logsumexp formula (exact Stein rho, alpha_pool, conv6 spatial corr, ridge lambda, temperature T, own_weight) across 6 diverse 128D worlds, save top refined pure-weight candidates, and build a diverse visual-archetype probe set for auditing.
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

def phi_T(u, T=1.0):
    au = np.abs(u)
    if T <= 1e-4:
        return au
    return au + T * np.log1p(np.exp(-2.0 * au / T))

def make_trunk(mode="c6_sp0.8", mean_g_target=0.55, alpha_pool=0.5):
    if mode == "I":
        mu_g0 = np.full(128, mean_g_target)
        Sig_g_w = np.eye(128) * (mean_g_target**2 * (np.pi - 1.0)) * alpha_pool
        return mu_g0, Sig_g_w
    c6_m = c6_w[:, :, :, 0]
    if mode == "c56":
        c5_dc = c5_w.sum(axis=(2, 3))
        S5 = c5_dc @ c5_dc.T
        sd5 = np.sqrt(np.maximum(np.diag(S5), 1e-12))
        c5c = np.clip(S5 / (sd5[:, None] * sd5[None, :]), -1.0, 1.0)
        th5 = np.arccos(c5c)
        C_in = (sd5[:, None]*sd5[None,:]/(2*np.pi))*(np.sin(th5)+(np.pi-th5)*c5c) - np.outer(sd5, sd5)/(2*np.pi)
        rho_sp = 0.8
    elif mode == "c6_sp0.8":
        C_in = np.eye(128); rho_sp = 0.8
    elif mode == "c6_sp0.5":
        C_in = np.eye(128); rho_sp = 0.5
    else:
        C_in = np.eye(128); rho_sp = 1.0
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
    return E_g_raw * sc, Sig_g_raw * (sc**2) * alpha_pool

def precompute_mix20(mode="c6_sp0.8", alpha_pool=0.5, target_self_logit=5.0, diag_shrink=0.0):
    mu_g0, Sig_g_w = make_trunk(mode=mode, alpha_pool=alpha_pool)
    if diag_shrink > 0:
        Sig_g_w = (1.0 - diag_shrink) * Sig_g_w + diag_shrink * np.diag(np.diag(Sig_g_w))
    mu_s0 = fc1_w @ mu_g0 + fc1_b
    S_s0 = fc1_w @ Sig_g_w @ fc1_w.T
    sd_s0 = np.sqrt(np.maximum(np.diag(S_s0), 1e-12))
    p_act0 = norm.cdf(mu_s0 / sd_s0)
    V_breeds = (p_act0[None, :] * Wc) @ fc1_w
    d_unit = V_breeds @ Sig_g_w @ fc1_w.T
    eh_test = np.array([rcm(mu_s0 + d_unit[i], sd_s0) for i in range(20)])
    z_test = eh_test @ Wc.T + bc[None, :]
    gamma = target_self_logit / max(np.mean([z_test[i, i] for i in range(20)]), 1e-6)
    d_mu_s = d_unit * gamma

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
    return dict(mu_s0=mu_s0, d_mu_s=d_mu_s, S_s0=S_s0, sd_s0=sd_s0, Sig_g_w=Sig_g_w,
                E_h=E_h_list, E_hh=E_hh_list, Cov_h=Cov_h_list, p_act=p_act_list)

def solve_mix20(ctx, lam=0.15, T=1.0, own_weight=0.0, exact_stein_denom=True):
    mu_s0, d_mu_s, sd_s0, Sig_g_w = ctx['mu_s0'], ctx['d_mu_s'], ctx['sd_s0'], ctx['Sig_g_w']
    E_h_list, E_hh_list, Cov_h_list, p_act_list = ctx['E_h'], ctx['E_hh'], ctx['Cov_h'], ctx['p_act']
    W_phi = np.zeros((10, 128))
    b_phi = np.zeros(10)
    for k, (a, b) in enumerate(pairs):
        if own_weight <= 0.0:
            pi = np.full(20, 1.0 / 20.0)
        else:
            pi = np.full(20, (1.0 - own_weight) / 18.0)
            pi[a] = 0.5 * own_weight
            pi[b] = 0.5 * own_weight
        E_h_mix = np.tensordot(pi, E_h_list, axes=1)
        E_hh_mix = np.tensordot(pi, E_hh_list, axes=1)
        Cov_h_mix = E_hh_mix - np.outer(E_h_mix, E_h_mix)
        tr_m = np.trace(Cov_h_mix) / 128.0
        Cov_inv = np.linalg.inv(Cov_h_mix + lam * tr_m * np.eye(128))

        E_phi_mix = 0.0
        E_h_phi_mix = np.zeros(128)
        for i in range(20):
            mu_si = mu_s0 + d_mu_s[i]
            mu_u = float(W_diff[k] @ E_h_list[i] + b_diff[k])
            sig_u = np.sqrt(max(float(W_diff[k] @ Cov_h_list[i] @ W_diff[k]), 1e-12))
            vk = fc1_w.T @ (p_act_list[i] * W_diff[k])
            cov_su = fc1_w @ (Sig_g_w @ vk)
            denom_u = sig_u if exact_stein_denom else np.sqrt(max(float(vk @ Sig_g_w @ vk), 1e-12))
            rho = np.clip(cov_su / (sd_s0 * denom_u + 1e-12), -0.9999, 0.9999)

            u_vals = mu_u + sig_u * z_pts
            p_vals = phi_T(u_vals, T=T)
            E_p_i = float(np.sum(w_pts * p_vals))
            A_jn = mu_si[:, None] + (sd_s0 * rho)[:, None] * z_pts[None, :]
            B_j = sd_s0 * np.sqrt(np.maximum(1.0 - rho**2, 0.0))
            E_hp_i = rcm(A_jn, B_j[:, None]) @ (w_pts * p_vals)
            E_phi_mix += pi[i] * E_p_i
            E_h_phi_mix += pi[i] * E_hp_i

        Cov_hp_mix = E_h_phi_mix - E_h_mix * E_phi_mix
        w_k = Cov_inv @ Cov_hp_mix
        b_k = E_phi_mix - float(w_k @ E_h_mix)
        W_phi[k] = w_k
        b_phi[k] = b_k
    W_out = W_mean + W_phi
    b_out = b_mean + b_phi
    W_out -= W_out.mean(axis=0, keepdims=True)
    b_out -= b_out.mean()
    return W_out, b_out

def eval_128d(w, b, ctx):
    mu_h, Sig_h = ctx['E_h'], ctx['Cov_h']
    accs = np.zeros(20)
    for i in range(20):
        c = breed_to_class[i]
        others = [m for m in range(10) if m != c]
        z_mean = w @ mu_h[i] + b
        mu_d = z_mean[others] - z_mean[c]
        W_diff_c = w[others] - w[c][None, :]
        cov_d = W_diff_c @ Sig_h[i] @ W_diff_c.T
        cov_d = 0.5 * (cov_d + cov_d.T) + 1e-9 * np.eye(9)
        accs[i] = multivariate_normal.cdf(-mu_d, mean=np.zeros(9), cov=cov_d, abseps=1e-4, releps=1e-4)
    return accs

# Precompute 6 diverse evaluation worlds
worlds = [
    ("W_dc_p5_z5",  precompute_mix20("c6_dc",    0.5, 5.0)),
    ("W_sp8_p5_z5", precompute_mix20("c6_sp0.8", 0.5, 5.0)),
    ("W_sp5_p4_z3", precompute_mix20("c6_sp0.5", 0.4, 3.0)),
    ("W_c56_p6_z6", precompute_mix20("c56",      0.6, 6.0)),
    ("W_dc_p1_z5",  precompute_mix20("c6_dc",    1.0, 5.0)),
    ("W_I_p5_z5",   precompute_mix20("I",        0.5, 5.0)),
]

# Precompute design contexts
ctx_sp8_p5 = worlds[1][1]
ctx_dc_p5  = worlds[0][1]
ctx_dc_p1  = worlds[4][1]
ctx_sp8_sh = precompute_mix20("c6_sp0.8", 0.5, 5.0, diag_shrink=0.15)

configs = [
    ("Naive mean",             None),
    ("sp8_p5 l=0.30 T=1.0 o=0",   solve_mix20(ctx_sp8_p5, lam=0.30, T=1.0, own_weight=0.0)),
    ("sp8_p5 l=0.15 T=1.0 o=0",   solve_mix20(ctx_sp8_p5, lam=0.15, T=1.0, own_weight=0.0)),
    ("sp8_p5 l=0.05 T=1.0 o=0",   solve_mix20(ctx_sp8_p5, lam=0.05, T=1.0, own_weight=0.0)),
    ("sp8_p5 l=0.15 T=0.0 o=0",   solve_mix20(ctx_sp8_p5, lam=0.15, T=0.0, own_weight=0.0)),
    ("sp8_p5 l=0.15 T=1.5 o=0",   solve_mix20(ctx_sp8_p5, lam=0.15, T=1.5, own_weight=0.0)),
    ("sp8_p5 l=0.15 T=1.0 o=.3",  solve_mix20(ctx_sp8_p5, lam=0.15, T=1.0, own_weight=0.3)),
    ("sp8_p5 l=0.08 T=1.0 o=.3",  solve_mix20(ctx_sp8_p5, lam=0.08, T=1.0, own_weight=0.3)),
    ("sp8_p5 l=0.15 T=0.5 o=.3",  solve_mix20(ctx_sp8_p5, lam=0.15, T=0.5, own_weight=0.3)),
    ("sp8_sh l=0.15 T=1.0 o=.3",  solve_mix20(ctx_sp8_sh, lam=0.15, T=1.0, own_weight=0.3)),
    ("dc_p5  l=0.15 T=1.0 o=.3",  solve_mix20(ctx_dc_p5,  lam=0.15, T=1.0, own_weight=0.3)),
    ("dc_p1  l=0.15 T=1.0 o=.3",  solve_mix20(ctx_dc_p1,  lam=0.15, T=1.0, own_weight=0.3)),
]
configs[0] = ("Naive mean", (W_mean, b_mean))

print("=== Pure Weight-Space Sweep across 6 Diverse 128D Worlds ===")
hdr = f"{'Config':26s} | " + " | ".join([f"{wn:11s}" for wn, _ in worlds]) + " |  Mean |  |W|  | b_rng"
print(hdr)
print("-" * len(hdr))
for nm, (w, b) in configs:
    vs = [100.0 * eval_128d(w, b, wctx).mean() for _, wctx in worlds]
    print(f"{nm:26s} | " + " | ".join([f"{v:11.2f}" for v in vs]) + f" | {np.mean(vs):5.2f} | {np.linalg.norm(w):5.2f} | [{b.min():+.2f},{b.max():+.2f}]")

# Save 4 clean refined pure-weight candidates for EXECUTE verification!
to_save = {
    "cand_ref_sp8_l15_o0":  configs[2][1],
    "cand_ref_sp8_l15_o3":  configs[6][1],
    "cand_ref_sp8_l08_o3":  configs[7][1],
    "cand_ref_sp8sh_l15_o3":configs[9][1],
}
for fn, (w, b) in to_save.items():
    np.savez(f"/work/{fn}.npz", new_fc2_w=w, new_fc2_b=b)
    print(f"Saved /work/{fn}.npz")

# Also generate 16 visually diverse pet-color/pattern archetypes (/work/probes_div16.npy)
# Spanning dark/black, white/fluffy, fawn+black-mask, brown+tan, blue-grey, mottled grey, white+brown-spots, ginger-striped, cream-pointed!
def rgb_to_x(rgb_01):
    return (np.clip(rgb_01, 0.0, 1.0) - 0.5) / 0.25

def make_pet_archetype(rng, bg_rgb, body_rgb, patch_rgb=None, mask_rgb=None, fur_power=1.6, fur_amp=0.16, stripe=0.0):
    H, W_ = 64, 64
    fy = np.fft.fftfreq(H)[:, None]
    fx = np.fft.fftfreq(W_)[None, :]
    f2 = fx**2 + fy**2
    amp = 1.0 / (f2 + (1.0/64.0)**2)**(fur_power / 2.0)
    amp[0, 0] = 0.0
    bg_noise = np.fft.ifft2(np.fft.fft2(rng.standard_normal((H, W_))) * amp).real
    bg_noise /= (bg_noise.std() + 1e-12)
    fg_noise = np.fft.ifft2(np.fft.fft2(rng.standard_normal((H, W_))) * amp).real
    fg_noise /= (fg_noise.std() + 1e-12)
    yy, xx = np.mgrid[0:64, 0:64]
    # Soft animal silhouette (head + body)
    r_head = ((yy - 24.0)/13.0)**2 + ((xx - 32.0)/13.0)**2
    r_body = ((yy - 46.0)/16.0)**2 + ((xx - 32.0)/17.0)**2
    # Two pointed or floppy ears
    r_e1 = ((yy - 12.0)/6.0)**2 + ((xx - 23.0)/4.5)**2
    r_e2 = ((yy - 12.0)/6.0)**2 + ((xx - 41.0)/4.5)**2
    sil = np.clip(np.exp(-0.7*r_head**2) + np.exp(-0.7*r_body**2) + 0.8*np.exp(-0.8*r_e1**2) + 0.8*np.exp(-0.8*r_e2**2), 0.0, 1.0)
    img = np.zeros((3, H, W_))
    for c in range(3):
        bg = bg_rgb[c] + 0.14 * bg_noise
        fg = body_rgb[c] + fur_amp * fg_noise
        if stripe != 0.0:
            fg += stripe * np.sin(2.0 * np.pi * (yy * 0.12 + xx * 0.05 + 0.5 * fg_noise))
        img[c] = (1.0 - sil) * bg + sil * fg
    if patch_rgb is not None:
        # Large irregular coat patch (e.g. Bulldog, Boxer, Setter, MinPin)
        p_mask = sil * (1.0 / (1.0 + np.exp(-3.0 * (fg_noise - 0.1))))
        for c in range(3):
            img[c] = (1.0 - p_mask) * img[c] + p_mask * (patch_rgb[c] + 0.08 * fg_noise)
    if mask_rgb is not None:
        # Dark muzzle/face mask (Pug, Birman, Ragdoll, Boxer, Leonberger)
        m_mask = np.exp(-0.5 * (((yy - 26.0)/7.0)**2 + ((xx - 32.0)/7.0)**2))
        for c in range(3):
            img[c] = (1.0 - m_mask) * img[c] + m_mask * (mask_rgb[c] + 0.05 * fg_noise)
    # Two dark eyes
    eyes = np.exp(-0.5 * (((yy - 21.0)/2.0)**2 + ((xx - 27.0)/2.0)**2)) + np.exp(-0.5 * (((yy - 21.0)/2.0)**2 + ((xx - 37.0)/2.0)**2))
    img *= (1.0 - 0.8 * eyes[None, :, :])
    return rgb_to_x(img)

rng = np.random.default_rng(777)
specs = [
    ((0.35, 0.48, 0.25), (0.94, 0.94, 0.93), None,               None,               1.5, 0.07, 0.0),  # Samoyed (white fluffy)
    ((0.50, 0.52, 0.48), (0.45, 0.45, 0.46), (0.15, 0.15, 0.16), (0.12, 0.12, 0.13), 1.3, 0.18, 0.0),  # Keeshond (silver/black fluffy)
    ((0.55, 0.50, 0.45), (0.86, 0.78, 0.64), None,               (0.14, 0.12, 0.11), 1.8, 0.06, 0.0),  # Pug (fawn + black mask)
    ((0.40, 0.45, 0.35), (0.14, 0.11, 0.10), (0.58, 0.30, 0.14), None,               1.8, 0.07, 0.0),  # MinPin (black & tan)
    ((0.32, 0.45, 0.22), (0.90, 0.90, 0.88), (0.55, 0.35, 0.20), None,               1.7, 0.08, 0.0),  # AmerBulldog (white + brown patch)
    ((0.35, 0.45, 0.25), (0.68, 0.42, 0.20), (0.88, 0.88, 0.86), (0.15, 0.12, 0.10), 1.8, 0.08, 0.0),  # Boxer (fawn + white + black mask)
    ((0.45, 0.50, 0.35), (0.72, 0.52, 0.28), (0.35, 0.25, 0.15), (0.15, 0.12, 0.10), 1.4, 0.14, 0.0),  # Leonberger (golden-brown + mask)
    ((0.55, 0.60, 0.50), (0.10, 0.10, 0.11), None,               None,               1.5, 0.06, 0.0),  # Newfoundland (solid black)
    ((0.72, 0.68, 0.62), (0.08, 0.08, 0.09), None,               None,               1.9, 0.04, 0.0),  # Bombay (sleek black on indoor)
    ((0.62, 0.58, 0.54), (0.42, 0.46, 0.52), None,               None,               1.9, 0.05, 0.0),  # Russian Blue (blue-grey smooth)
    ((0.40, 0.35, 0.30), (0.92, 0.89, 0.84), None,               (0.30, 0.22, 0.18), 1.6, 0.06, 0.0),  # Birman/Ragdoll (cream + seal point)
    ((0.35, 0.48, 0.25), (0.86, 0.84, 0.80), (0.20, 0.20, 0.22), None,               1.3, 0.14, 0.0),  # EngSetter (white + dark speckles)
    ((0.40, 0.48, 0.32), (0.58, 0.38, 0.20), None,               None,               1.5, 0.12, 0.0),  # CockerSpan (golden/brown)
    ((0.55, 0.50, 0.45), (0.85, 0.80, 0.72), (0.65, 0.58, 0.50), None,               1.3, 0.16, 0.0),  # Havanese (cream fluffy)
    ((0.50, 0.48, 0.42), (0.62, 0.44, 0.24), (0.25, 0.28, 0.34), None,               1.3, 0.15, 0.0),  # Yorkie (tan + steel-blue)
    ((0.45, 0.42, 0.35), (0.70, 0.48, 0.26), None,               None,               1.5, 0.12, 0.10), # Bengal/Abyssinian (warm striped)
]
X_div = np.stack([make_pet_archetype(rng, *sp).reshape(-1) for sp in specs], axis=0).astype(np.float64)
np.save("/work/probes_div16.npy", X_div)
print("Saved /work/probes_div16.npy:", X_div.shape)
