# WHY: Construct 5 principled analytic candidate output layers from the weights W and prepare 16 diverse synthetic scenes for diagnostic EXECUTE verification against the source network's exact merged logsumexp posterior.
import numpy as np
from scipy.optimize import minimize
from scipy.special import ndtr

breeds = [
    "Abyssinian", "Birman", "Bombay", "Egyptian Mau", "Ragdoll",
    "Russian Blue", "American Bulldog", "American Pit Bull Terrier", "Boxer", "Havanese",
    "Japanese Chin", "Keeshond", "Leonberger", "Miniature Pinscher", "Newfoundland",
    "Pomeranian", "Pug", "Samoyed", "Staffordshire Bull Terrier", "Yorkshire Terrier"
]
pairs = [
    (0, 3), (6, 8), (2, 5), (11, 17), (13, 16),
    (15, 19), (12, 14), (7, 18), (9, 10), (1, 4),
]
breed_to_class = np.array([0]*20)
for c, (a, b) in enumerate(pairs):
    breed_to_class[a] = c
    breed_to_class[b] = c

fc2_w = W['fc2_w'].astype(np.float64)
fc2_b = W['fc2_b'].astype(np.float64)
fc1_w = W['fc1_w'].astype(np.float64)
fc2_wc = fc2_w - fc2_w.mean(axis=0, keepdims=True)
fc2_bc = fc2_b - fc2_b.mean()
u1 = np.ones(128, dtype=np.float64) / np.sqrt(128.0)
P_perp = np.eye(128) - np.outer(u1, u1)
wc_perp = fc2_wc @ P_perp
S_perp = np.array([0.5 * (wc_perp[a] + wc_perp[b]) for a, b in pairs])
D_perp = np.array([0.5 * (wc_perp[a] - wc_perp[b]) for a, b in pairs])

# Exact Cho-Saul ReLU covariance from fc1_w
def cho_saul_cov(Sigma_z):
    s = np.sqrt(np.maximum(np.diag(Sigma_z), 1e-12))
    rho = np.clip(Sigma_z / np.outer(s, s), -1.0, 1.0)
    theta = np.arccos(rho)
    cov = np.outer(s, s) / (2.0 * np.pi) * (np.sqrt(np.maximum(0.0, 1.0 - rho**2)) + rho * (np.pi - theta) - 1.0)
    return 0.5 * (cov + cov.T)

M_cs = cho_saul_cov(fc1_w @ fc1_w.T)
L = 7.0
q_cs = np.einsum('ij,jk,ik->i', wc_perp, M_cs, wc_perp)
y_tot = fc2_wc @ u1 + fc2_bc / L
A_fit = np.column_stack([q_cs, np.ones(20)])
c_fit, _, _, _ = np.linalg.lstsq(A_fit, y_tot, rcond=None)
alpha_cs = -c_fit[0]
resid_tot = y_tot - A_fit @ c_fit
avg_resid = np.array([0.5 * (resid_tot[a] + resid_tot[b]) for a, b in pairs])
avg_resid -= avg_resid.mean()

Sig0_cs = 2.0 * alpha_cs * L * (P_perp @ M_cs @ P_perp)
beta_design = 0.4

# 1. Naive pair average
W_naive = np.array([0.5 * (fc2_w[a] + fc2_w[b]) for a, b in pairs], dtype=np.float64)
B_naive = np.array([0.5 * (fc2_b[a] + fc2_b[b]) for a, b in pairs], dtype=np.float64)

# 2. Pooled LDA (CS, beta=0.4)
gamma = 0.1 / beta_design
K = np.eye(10) / gamma + D_perp @ Sig0_cs @ D_perp.T
W_lda_p = S_perp - (S_perp @ Sig0_cs @ D_perp.T) @ np.linalg.inv(K) @ D_perp
B_lda = -0.5 * np.einsum('ij,jk,ik->i', S_perp, Sig0_cs, W_lda_p)
B_lda -= B_lda.mean()
# Scale ratio of W_lda_p relative to S_perp
sc_lda = np.sum(W_lda_p * S_perp) / np.sum(S_perp**2)
c_lda_blend = (B_lda / L) + 0.5 * sc_lda * avg_resid
W_lda_full = W_lda_p + np.outer(c_lda_blend, u1)
B_lda_full = np.zeros(10, dtype=np.float64)

# 3. Probit weight-only optimizer (CS, beta=0.4)
_, _, Vtq = np.linalg.svd(wc_perp, full_matrices=False)
Q = Vtq[:19].T
Sig_q = 0.5 * (Q.T @ Sig0_cs @ Q + (Q.T @ Sig0_cs @ Q).T)
wc_q = wc_perp @ Q
mu_q = wc_q @ Sig_q
Sig_noise = beta_design * Sig_q
target_norm2 = np.sum((W_lda_p @ Q)**2)
mask = np.ones((20, 10), dtype=bool)
mask[np.arange(20), breed_to_class] = False

def obj_grad(params):
    A = params[:190].reshape(10, 19)
    B = params[190:200]
    M_mat = mu_q @ A.T + B[None, :]
    AS = A @ Sig_noise
    G = AS @ A.T
    dg = np.diag(G)
    V = np.maximum(dg[:, None] + dg[None, :] - 2.0 * G, 1e-8)
    c_idx = breed_to_class
    diff_M = M_mat - M_mat[np.arange(20), c_idx][:, None]
    sd = np.sqrt(V[c_idx, :])
    z = diff_M / sd
    phi_val = np.where(mask, ndtr(z), 0.0)
    a_n2 = np.sum(A**2)
    loss = np.sum(phi_val) / 20.0 + 0.01 * (a_n2 - target_norm2)**2 + 0.5e-5 * a_n2
    dphi = np.where(mask, np.exp(-0.5 * z**2) / np.sqrt(2.0 * np.pi), 0.0) / 20.0
    d_diffM = dphi / sd
    dM = d_diffM.copy()
    dM[np.arange(20), c_idx] -= d_diffM.sum(axis=1)
    gB = dM.sum(axis=0)
    gA = dM.T @ mu_q + (0.04 * (a_n2 - target_norm2) + 1e-5) * A
    dV_j = dphi * (-0.5 * z / V[c_idx, :])
    Wv = np.zeros((10, 10))
    np.add.at(Wv, c_idx, dV_j)
    W_sym = 2.0 * (Wv + Wv.T)
    gA += (W_sym.sum(axis=1)[:, None] * A - W_sym @ A) @ Sig_noise
    return loss, np.concatenate([gA.ravel(), gB])

res = minimize(obj_grad, np.concatenate([(W_lda_p @ Q).ravel(), B_lda]), jac=True, method='L-BFGS-B', options={'ftol': 1e-14, 'gtol': 1e-9, 'maxiter': 2000})
print("Probit optimization success:", res.success, "loss:", round(res.fun, 5), "grad_norm:", f"{np.linalg.norm(res.jac):.2e}")
A_opt = res.x[:190].reshape(10, 19); A_opt -= A_opt.mean(axis=0, keepdims=True)
B_opt = res.x[190:200]; B_opt -= B_opt.mean()
W_pr_p = A_opt @ Q.T
# Match logit scale cleanly to W_lda_p (projection onto W_lda_p)
sc_pr = np.sum(W_pr_p * W_lda_p) / np.sum(W_pr_p**2)
W_pr_p *= sc_pr
B_pr = B_opt * sc_pr
sc_rel = np.sum(W_pr_p * S_perp) / np.sum(S_perp**2)
print(f"Scale relative to S_perp: sc_lda={sc_lda:.4f}, sc_rel(Probit)={sc_rel:.4f}")

def save_cand(path, W10, B10):
    np.savez(path, new_fc2_w=W10.astype(np.float64), new_fc2_b=B10.astype(np.float64))

save_cand("/work/cand_naive.npz", W_naive, B_naive)
save_cand("/work/cand_lda.npz", W_lda_full, B_lda_full)
save_cand("/work/cand_probit_th.npz",    W_pr_p + np.outer(B_pr / L, u1), np.zeros(10))
save_cand("/work/cand_probit_blend.npz", W_pr_p + np.outer(B_pr / L + 0.5 * sc_rel * avg_resid, u1), np.zeros(10))
save_cand("/work/cand_probit_delta.npz", W_pr_p + np.outer(B_pr / L + 1.0 * sc_rel * avg_resid, u1), np.zeros(10))

print("\nSaved 5 candidates. Summary of row norms and u1 components:")
for name, path in [
    ("naive", "/work/cand_naive.npz"),
    ("lda(blend)", "/work/cand_lda.npz"),
    ("probit_th", "/work/cand_probit_th.npz"),
    ("probit_blend", "/work/cand_probit_blend.npz"),
    ("probit_delta", "/work/cand_probit_delta.npz"),
]:
    c = np.load(path)
    wc = c['new_fc2_w'] - c['new_fc2_w'].mean(axis=0, keepdims=True)
    print(f"  {name:14s}: ||W||_F={np.linalg.norm(wc):.3f}, u1_comp={np.round(wc@u1, 3)}")

# 4. Create 16 diverse synthetic pet-like scenes (/work/probes3.npy) covering broad visual variety
rng = np.random.default_rng(777)
H, W_img = 64, 64
yy, xx = np.meshgrid(np.linspace(-1, 1, H), np.linspace(-1, 1, W_img), indexing='ij')

def pink(rng, beta=1.5, ch=3):
    fy = np.fft.fftfreq(H)[:, None]
    fx = np.fft.fftfreq(W_img)[None, :]
    r = np.sqrt(fx**2 + fy**2)
    amp = np.where(r > 0, np.power(np.where(r > 0, r, 1.0), -beta), 0.0)
    out = np.zeros((ch, H, W_img), dtype=np.float32)
    for ch_i in range(ch):
        spec = amp * np.exp(1j * rng.uniform(0, 2*np.pi, size=(H, W_img)))
        im = np.fft.ifft2(spec).real
        out[ch_i] = im / (im.std() + 1e-8)
    return out

# 16 diverse synthetic pet archetypes (varied colors, spots, masks, bicolors, coats, backgrounds)
specs = [
    ("abyssinian_warm_ticked",    (0.8, 0.3, -0.4), (-0.3, -0.2, -0.1), 0.5, 0.8, "solid"),
    ("egyptian_mau_spotted",      (0.1, 0.1,  0.0), ( 0.4,  0.3,  0.2), 0.7, 1.2, "spotted"),
    ("bulldog_white_patches",     (1.3, 1.2,  1.1), (-0.4,  0.3, -0.6), 0.4, 1.5, "bicolor_brown"),
    ("boxer_fawn_blackmask",      (0.9, 0.3, -0.4), (-0.5,  0.4, -0.7), 0.35, 1.5, "darkmask"),
    ("bombay_solid_black",        (-1.6, -1.6, -1.5), (0.6, 0.5, 0.3), 0.2, 1.5, "solid"),
    ("russian_blue_gray",         (-0.3, -0.25, -0.1), (0.5, 0.4, 0.3), 0.25, 1.5, "solid"),
    ("keeshond_silver_blackface", (0.2, 0.2, 0.2), (-0.4, 0.3, -0.5), 0.55, 1.0, "darkmask"),
    ("samoyed_pure_white",        (1.6, 1.6, 1.5), (-0.5, 0.4, -0.7), 0.3, 1.2, "solid"),
    ("minpin_black_and_tan",      (-1.3, -1.3, -1.3), (0.5, 0.3, 0.0), 0.3, 1.5, "tanpoints"),
    ("pug_fawn_darkmuzzle",       (1.0, 0.7, 0.2), (-0.2, -0.1, 0.1), 0.3, 1.5, "darkmask"),
    ("pomeranian_orange_fluff",   (1.3, 0.4, -0.6), (0.2, 0.3, 0.2), 0.55, 0.9, "solid"),
    ("yorkie_tan_silver",         (0.6, 0.2, -0.4), (0.3, 0.3, 0.3), 0.55, 1.0, "bicolor_dark"),
    ("leonberger_golden_mask",    (0.8, 0.2, -0.6), (-0.6, 0.2, -0.8), 0.45, 1.2, "darkmask"),
    ("newfoundland_big_black",    (-1.5, -1.5, -1.4), (-0.4, 0.2, -0.6), 0.35, 1.2, "solid"),
    ("pitbull_brindle_short",     (0.3, 0.1, -0.2), (-0.3, 0.2, -0.5), 0.45, 1.4, "striped"),
    ("birman_cream_darkpoints",   (1.3, 1.1, 0.8), (0.1, 0.0, -0.1), 0.3, 1.5, "darkmask"),
]

p3 = []
for name, fg, bg, ta, beta_t, pat in specs:
    fg_t = pink(rng, beta_t, 3)
    bg_t = pink(rng, 1.6, 3)
    # Pet-like head + body silhouette
    body = np.exp(-0.5 * ((xx/0.48)**2 + ((yy-0.25)/0.45)**2)**2)
    head = np.exp(-0.5 * ((xx/0.30)**2 + ((yy+0.25)/0.28)**2)**2)
    ear_l = np.exp(-0.5 * (((xx+0.22)/0.10)**2 + ((yy+0.52)/0.14)**2)**2)
    ear_r = np.exp(-0.5 * (((xx-0.22)/0.10)**2 + ((yy+0.52)/0.14)**2)**2)
    mask = np.clip(np.maximum.reduce([body, head, ear_l, ear_r]), 0.0, 1.0)
    im = np.zeros((3, H, W_img), dtype=np.float32)
    for c in range(3):
        f_l = fg[c] + ta * (0.8 * fg_t[0] + 0.2 * fg_t[c])
        b_l = bg[c] + 0.4 * (0.7 * bg_t[0] + 0.3 * bg_t[c])
        im[c] = mask * f_l + (1.0 - mask) * b_l
    if pat == "spotted":
        sp = (np.sin(6*np.pi*xx) * np.sin(6*np.pi*yy) > 0.3).astype(np.float32)
        im -= 1.0 * mask[None] * sp[None]
    elif pat == "darkmask":
        dm = np.exp(-((xx/0.16)**2 + ((yy+0.20)/0.15)**2))
        im -= 1.8 * dm[None]
    elif pat == "bicolor_brown":
        patch = (xx > 0.05).astype(np.float32) * mask
        im[0] -= 0.7 * patch; im[1] -= 1.1 * patch; im[2] -= 1.6 * patch
    elif pat == "bicolor_dark":
        patch = (yy > 0.05).astype(np.float32) * mask
        im -= 1.2 * patch[None]
    elif pat == "tanpoints":
        tp = np.exp(-((xx/0.25)**2 + ((yy-0.25)/0.25)**2)) * mask
        im[0] += 1.8 * tp; im[1] += 1.2 * tp; im[2] += 0.4 * tp
    elif pat == "striped":
        st = np.sin(7*np.pi*(xx + 0.4*yy))
        im += 0.4 * mask[None] * st[None]
    p3.append(np.clip(im, -2.0, 2.0).astype(np.float32))

arr3 = np.stack(p3, axis=0).reshape(16, -1).astype(np.float32)
np.save("/work/probes3.npy", arr3)
np.save("/work/probes3_names.npy", np.array([s[0] for s in specs]))
print("Saved /work/probes3.npy:", arr3.shape)
