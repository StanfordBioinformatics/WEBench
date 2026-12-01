# WHY: Compute exact 9D MVN accuracies of candidate linear heads across covariance worlds, inspect fc2_wc energy decomposition across fc1_w subspaces, and prepare 16 nuisance-perturbed synthetic probes for Pass 2.
import numpy as np
from scipy.stats import multivariate_normal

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
breed_to_class = {b: c for c, p in enumerate(pairs) for b in p}

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
fc1_w = W['fc1_w']
fc2_wc = fc2_w - fc2_w.mean(axis=0, keepdims=True)
fc2_bc = fc2_b - fc2_b.mean()
u1 = np.ones(128) / np.sqrt(128)
P_perp = np.eye(128) - np.outer(u1, u1)
wc_perp = fc2_wc @ P_perp
S_perp = np.array([0.5 * (wc_perp[a] + wc_perp[b]) for a, b in pairs])
D_perp = np.array([0.5 * (wc_perp[a] - wc_perp[b]) for a, b in pairs])

U1, S1, Vt1 = np.linalg.svd(fc1_w, full_matrices=True)

# 1. Decompose fc2_wc into u1 vs SVs 0..7, 8..18, 19..127
e_u1 = np.sum((fc2_wc @ u1)**2)
e_tot = np.sum(fc2_wc**2)
e_perp_U1 = np.sum((wc_perp @ U1)**2, axis=0)
print(f"fc2_wc Frobenius^2 = {e_tot:.4f}: along u1 = {e_u1:.4f} ({100*e_u1/e_tot:.1f}%), perp = {e_tot-e_u1:.4f}")
print(f"  wc_perp energy in fc1 U1[:8]:    {e_perp_U1[:8].sum():.4f} ({100*e_perp_U1[:8].sum()/(e_tot-e_u1):.1f}%)")
print(f"  wc_perp energy in fc1 U1[8:19]:  {e_perp_U1[8:19].sum():.4f} ({100*e_perp_U1[8:19].sum()/(e_tot-e_u1):.1f}%)")
print(f"  wc_perp energy in fc1 U1[19:50]: {e_perp_U1[19:50].sum():.4f} ({100*e_perp_U1[19:50].sum()/(e_tot-e_u1):.1f}%)")
print(f"  wc_perp energy in fc1 U1[50:]:   {e_perp_U1[50:].sum():.4f} ({100*e_perp_U1[50:].sum()/(e_tot-e_u1):.1f}%)")

# Positive vs negative weight sums of fc2_w
w_pos = np.maximum(fc2_w, 0).sum(axis=1)
w_neg = np.maximum(-fc2_w, 0).sum(axis=1)
w_n2 = np.sum(fc2_w**2, axis=1)
print(f"corr(||w||^2, sum(w+))={np.corrcoef(w_n2, w_pos)[0,1]:+.4f}, corr(||w||^2, sum(w-))={np.corrcoef(w_n2, w_neg)[0,1]:+.4f}")

# 2. Exact 9D MVN accuracy function!
# For breed j with h ~ N(mu_j, Sigma):
#   correct iff for all k != c, (W_c - W_k)^T h + (B_c - B_k) > 0
#   equivalently, Y_k = (W_k - W_c)^T h + (B_k - B_c) < 0 for all k != c
#   Y ~ N(mean_Y, Cov_Y), P(all Y_k < 0) = mvn.cdf(zeros, mean=mean_Y, cov=Cov_Y)
def exact_10class_acc(W_p, B, Sigma_w, wc_p=wc_perp):
    mu = wc_p @ Sigma_w  # (20, 128)
    M_log = mu @ W_p.T + B[None, :]  # (20, 10)
    G = W_p @ Sigma_w @ W_p.T  # (10, 10)
    accs = []
    for j in range(20):
        c = breed_to_class[j]
        others = [k for k in range(10) if k != c]
        # mean of Y_k = L_k - L_c at mu_j
        mean_Y = M_log[j, others] - M_log[j, c]  # (9,)
        # Cov(Y_k, Y_l) = Cov(L_k - L_c, L_l - L_c) = G[k,l] - G[k,c] - G[c,l] + G[c,c]
        Cov_Y = G[np.ix_(others, others)] - G[others, c][:, None] - G[c, others][None, :] + G[c, c]
        Cov_Y = 0.5 * (Cov_Y + Cov_Y.T)
        # Normalize to correlation matrix for numerical stability
        sd = np.sqrt(np.maximum(np.diag(Cov_Y), 1e-12))
        z_upper = -mean_Y / sd
        Corr_Y = Cov_Y / np.outer(sd, sd)
        # Ensure strict PD
        Corr_Y = Corr_Y + 1e-9 * np.eye(9)
        p = multivariate_normal.cdf(z_upper, mean=np.zeros(9), cov=Corr_Y, rng=np.random.default_rng(0))
        accs.append(float(p))
    return 100.0 * np.mean(accs), accs

def cho_saul_cov(Sigma_z):
    s = np.sqrt(np.maximum(np.diag(Sigma_z), 1e-12))
    rho = np.clip(Sigma_z / np.outer(s, s), -1.0, 1.0)
    theta = np.arccos(rho)
    cov = np.outer(s, s) / (2.0 * np.pi) * (np.sqrt(np.maximum(0.0, 1.0 - rho**2)) + rho * (np.pi - theta) - 1.0)
    return 0.5 * (cov + cov.T)

M_I = np.eye(128)
M_half = U1 @ np.diag(S1) @ U1.T
M_cs = cho_saul_cov(fc1_w @ fc1_w.T)
M_fc1 = fc1_w @ fc1_w.T

L = 7.0
def get_alpha(M):
    q = np.einsum('ij,jk,ik->i', wc_perp, M, wc_perp)
    A = np.column_stack([q, np.ones(20)])
    coef, _, _, _ = np.linalg.lstsq(A, fc2_wc @ u1, rcond=None)
    return -coef[0]

worlds = {
    "I":    2.0 * get_alpha(M_I)    * L * (P_perp @ M_I    @ P_perp),
    "half": 2.0 * get_alpha(M_half) * L * (P_perp @ M_half @ P_perp),
    "CS":   2.0 * get_alpha(M_cs)   * L * (P_perp @ M_cs   @ P_perp),
    "FC1":  2.0 * get_alpha(M_fc1)  * L * (P_perp @ M_fc1  @ P_perp),
}

b_enc_20 = L * (fc2_wc @ u1) + fc2_bc
b_enc_avg = np.array([0.5 * (b_enc_20[a] + b_enc_20[b]) for a, b in pairs])

def build_lda(Sd, gamma):
    if gamma == 0.0:
        W_p = S_perp.copy()
    else:
        K = np.eye(10) / gamma + D_perp @ Sd @ D_perp.T
        W_p = S_perp - (S_perp @ Sd @ D_perp.T) @ np.linalg.inv(K) @ D_perp
    B_th = -0.5 * np.einsum('ij,jk,ik->i', S_perp, Sd, W_p)
    d_q = np.einsum('ij,jk,ik->i', D_perp, Sd, D_perp)
    s_q = np.einsum('ij,jk,ik->i', S_perp, Sd, S_perp)
    B_delta = b_enc_avg + 0.5 * d_q + 0.5 * (s_q - np.einsum('ij,jk,ik->i', S_perp, Sd, W_p))
    return W_p, B_th, B_delta

print("\n--- EXACT 9D MVN 10-CLASS ACCURACY (%) ACROSS ALL 4 WORLDS (higher is better!) ---")
print(f"{'Design':30s} | {'World I':8s} | {'World .5':8s} | {'World CS':8s} | {'WorldFC1':8s} | {'AVG':7s}")
print("-" * 82)
design_list = [
    ("Naive avg (actual bias)", S_perp, b_enc_avg),
    ("Naive avg (LDA20 bias avg)", S_perp, -0.5 * np.array([0.5*(wc_perp[a]@worlds["CS"]@wc_perp[a] + wc_perp[b]@worlds["CS"]@wc_perp[b]) for a,b in pairs])),
]
for mname in ["I", "half", "CS", "FC1"]:
    for gamma in [0.0, 0.1, 0.2, 0.35, 0.5, 1.0]:
        W_p, B_th, B_delta = build_lda(worlds[mname], gamma)
        if gamma in [0.0, 0.1, 0.2, 0.35, 0.5, 1.0] and (mname in ["half", "CS"] or gamma in [0.1, 0.2]):
            design_list.append((f"LDA({mname:4s},g={gamma:4.2f}) [th]", W_p, B_th))
            if mname in ["half", "CS"] and gamma in [0.1, 0.2]:
                design_list.append((f"LDA({mname:4s},g={gamma:4.2f}) [delta]", W_p, B_delta))

for dname, W_p, B in design_list:
    vals = [exact_10class_acc(W_p, B, worlds[wn])[0] for wn in ["I", "half", "CS", "FC1"]]
    print(f"{dname:30s} | {vals[0]:7.2f}% | {vals[1]:7.2f}% | {vals[2]:7.2f}% | {vals[3]:7.2f}% | {np.mean(vals):6.2f}%")

# 3. Prepare Pass 2 probes: 4 distinct synthetic pet-like objects x 4 nuisance perturbations = 16 images
rng = np.random.default_rng(123)
H, W_img = 64, 64
yy, xx = np.meshgrid(np.linspace(-1, 1, H), np.linspace(-1, 1, W_img), indexing='ij')

def pink(rng, beta=1.5, ch=3):
    fy = np.fft.fftfreq(H)[:, None]
    fx = np.fft.fftfreq(W_img)[None, :]
    r = np.sqrt(fx**2 + fy**2)
    amp = np.where(r > 0, np.power(np.where(r > 0, r, 1.0), -beta), 0.0)
    out = np.zeros((ch, H, W_img), dtype=np.float32)
    for c in range(ch):
        spec = amp * np.exp(1j * rng.uniform(0, 2*np.pi, size=(H, W_img)))
        im = np.fft.ifft2(spec).real
        out[c] = im / (im.std() + 1e-8)
    return out

# 4 base scenes: (fg_rgb, bg_rgb, fg_tex_amp, bg_tex_amp, radius_y, radius_x)
scenes = [
    ("white_fluffy_on_grass", (1.3, 1.3, 1.2), (-0.5, 0.3, -0.7), 0.35, 0.45, 0.45, 0.40),
    ("black_cat_on_indoor",   (-1.4, -1.4, -1.3), (0.5, 0.3, 0.0), 0.25, 0.45, 0.42, 0.38),
    ("tan_dog_on_gray",       (0.7, 0.2, -0.5), (-0.1, -0.1, -0.1), 0.40, 0.40, 0.48, 0.42),
    ("gray_spotted_on_wood",  (-0.2, -0.2, -0.1), (0.6, 0.2, -0.3), 0.55, 0.35, 0.44, 0.40),
]
# 4 nuisance variants per scene: (dx, dy, scale, bright, contrast, flip)
variants = [
    (0.0,  0.0,  1.00,  0.00, 1.00, False),
    (0.18, -0.12, 0.85, +0.25, 1.15, False),
    (-0.15, 0.14, 1.15, -0.25, 0.85, True),
    (0.10, 0.15, 0.92, +0.10, 0.95, True),
]
probes2 = []
for sname, fg, bg, fta, bta, ry, rx in scenes:
    fg_tex = pink(rng, 1.3, 3)
    bg_tex = pink(rng, 1.6, 3)
    for dx, dy, sc, br, ct, flp in variants:
        y_s = (yy - dy) / (ry * sc)
        x_s = (xx - dx) / (rx * sc)
        mask = np.exp(-0.5 * (x_s**2 + y_s**2)**2)  # smooth oval body
        # add small ear/head bump on top
        mask_head = np.exp(-0.5 * (((xx - dx)/(0.22*sc))**2 + ((yy - dy + 0.35*sc)/(0.20*sc))**2)**2)
        mask = np.clip(np.maximum(mask, mask_head), 0.0, 1.0)
        bg_t = pink(rng, 1.6, 3)  # different background realization per photo!
        im = np.zeros((3, H, W_img), dtype=np.float32)
        for c in range(3):
            fg_layer = fg[c] + fta * (0.8 * fg_tex[0] + 0.2 * fg_tex[c])
            bg_layer = bg[c] + bta * (0.7 * bg_t[0] + 0.3 * bg_t[c])
            im[c] = mask * fg_layer + (1.0 - mask) * bg_layer
        im = ct * im + br
        if flp:
            im = im[:, :, ::-1].copy()
        probes2.append(np.clip(im, -2.0, 2.0).astype(np.float32))

arr2 = np.stack(probes2, axis=0).reshape(16, -1).astype(np.float32)
np.save("/work/probes2.npy", arr2)
print("\nSaved /work/probes2.npy:", arr2.shape)
