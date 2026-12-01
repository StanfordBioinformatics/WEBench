# WHY: Generate the final /work/answer.npz directly from our deterministic pure-weight Unified 20-Breed-Mixture ReLU logsumexp construction (sp8sh_T10_o3), verify all format/numerical constraints, and summarize the functional roles of the trunk blocks and fc1 hidden units for our final report.
import numpy as np
from scipy.stats import norm
from numpy.polynomial.hermite import hermgauss

fc1_w, fc1_b = W['fc1_w'], W['fc1_b']
fc2_w, fc2_b = W['fc2_w'], W['fc2_b']
c6_w = W['conv6_w']

Wc = fc2_w - fc2_w.mean(axis=0, keepdims=True)
bc = fc2_b - fc2_b.mean()

pairs = [
    (6, 8),   # class 0: American Bulldog, Boxer
    (13, 15), # class 1: Leonberger, Newfoundland
    (7, 18),  # class 2: American Pit Bull Terrier, Staffordshire Bull Terrier
    (2, 4),   # class 3: Birman, Ragdoll
    (12, 17), # class 4: Keeshond, Samoyed
    (11, 19), # class 5: Havanese, Yorkshire Terrier
    (14, 16), # class 6: Miniature Pinscher, Pug
    (3, 5),   # class 7: Bombay, Russian Blue
    (9, 10),  # class 8: English Cocker Spaniel, English Setter
    (0, 1),   # class 9: Abyssinian, Bengal
]
W_mean = np.array([0.5*(Wc[a] + Wc[b]) for a, b in pairs])
W_diff = np.array([0.5*(Wc[a] - Wc[b]) for a, b in pairs])
b_mean = np.array([0.5*(bc[a] + bc[b]) for a, b in pairs])
b_diff = np.array([0.5*(bc[a] - bc[b]) for a, b in pairs])

# 1. Exact pure-weight trunk model from conv6_w (spatial corr rho=0.8 across 7x1 kernel,
#    exact ReLU arc-cosine moments, BN unit output scale mean(g)=0.55, attention-pooling
#    variance factor alpha_pool=0.5, 15% diagonal shrinkage for robustness)
c6_m = c6_w[:, :, :, 0]  # (128, 128, 7)
idx = np.arange(7)
R_sp = 0.8 ** np.abs(idx[:, None] - idx[None, :])
S6 = np.einsum('oik,pil,kl->op', c6_m, c6_m, R_sp)
sd6 = np.sqrt(np.maximum(np.diag(S6), 1e-12))
cos6 = np.clip(S6 / (sd6[:, None] * sd6[None, :]), -1.0, 1.0)
th6 = np.arccos(cos6)
E_g_raw = sd6 / np.sqrt(2.0 * np.pi)
Sig_g_raw = (sd6[:, None]*sd6[None,:]/(2.0*np.pi))*(np.sin(th6)+(np.pi-th6)*cos6) - np.outer(E_g_raw, E_g_raw)
sc = 0.55 / E_g_raw.mean()
mu_g0 = E_g_raw * sc
Sig_g_w = Sig_g_raw * (sc**2) * 0.5
Sig_g_w = 0.85 * Sig_g_w + 0.15 * np.diag(np.diag(Sig_g_w))

# 2. Exact Gauss-Hermite bivariate normal ReLU moments across the 20-breed g-space mixture
gh_x, gh_w = hermgauss(32)
z_pts = np.sqrt(2.0) * gh_x
w_pts = gh_w / np.sqrt(np.pi)

def rcm(A, B):
    sB = np.maximum(B, 1e-12)
    t = A / sB
    return np.where(B < 1e-10, np.maximum(A, 0.0), A * norm.cdf(t) + sB * norm.pdf(t))

def relu_moments(mu_s, S_s):
    sd = np.sqrt(np.maximum(np.diag(S_s), 1e-12))
    cos_s = np.clip(S_s / (sd[:, None] * sd[None, :]), -1.0, 1.0)
    sin_s = np.sqrt(np.maximum(1.0 - cos_s**2, 0.0))
    E_hh = np.zeros_like(S_s)
    for zn, wn in zip(z_pts, w_pts):
        hi = np.maximum(mu_s + sd * zn, 0.0)
        E_hh += wn * (hi[:, None] * rcm(mu_s[None, :] + (sd[None, :] * cos_s) * zn, sd[None, :] * sin_s))
    E_hh = 0.5 * (E_hh + E_hh.T)
    E_h = rcm(mu_s, sd)
    return E_h, E_hh, E_hh - np.outer(E_h, E_h), sd

def phi_lse(u):
    au = np.abs(u)
    return au + np.log1p(np.exp(-2.0 * au))

mu_s0 = fc1_w @ mu_g0 + fc1_b
S_s0 = fc1_w @ Sig_g_w @ fc1_w.T
sd_s0 = np.sqrt(np.maximum(np.diag(S_s0), 1e-12))
p_act0 = norm.cdf(mu_s0 / sd_s0)

V_breeds = (p_act0[None, :] * Wc) @ fc1_w  # (20, 128) Stein directions in g-space
d_unit = V_breeds @ Sig_g_w @ fc1_w.T
eh_test = np.array([rcm(mu_s0 + d_unit[i], sd_s0) for i in range(20)])
z_test = eh_test @ Wc.T + bc[None, :]
gamma = 5.0 / np.mean([z_test[i, i] for i in range(20)])
d_mu_s = d_unit * gamma

E_h_list = np.zeros((20, 128))
E_hh_list = np.zeros((20, 128, 128))
Cov_h_list = np.zeros((20, 128, 128))
p_act_list = np.zeros((20, 128))
for i in range(20):
    mu_si = mu_s0 + d_mu_s[i]
    eh, ehh, ch, _ = relu_moments(mu_si, S_s0)
    E_h_list[i], E_hh_list[i], Cov_h_list[i] = eh, ehh, ch
    p_act_list[i] = norm.cdf(mu_si / sd_s0)

# 3. Linear MMSE reconstruction of log(2 cosh((z_a - z_b)/2)) using all 128 fc1 ReLU units
lam = 0.15
own_weight = 0.30
W_phi = np.zeros((10, 128), dtype=np.float64)
b_phi = np.zeros(10, dtype=np.float64)
for k, (a, b) in enumerate(pairs):
    pi = np.full(20, (1.0 - own_weight) / 18.0)
    pi[a] = 0.5 * own_weight
    pi[b] = 0.5 * own_weight
    E_h_mix = np.tensordot(pi, E_h_list, axes=1)
    E_hh_mix = np.tensordot(pi, E_hh_list, axes=1)
    Cov_h_mix = E_hh_mix - np.outer(E_h_mix, E_h_mix)
    Cov_inv = np.linalg.inv(Cov_h_mix + lam * (np.trace(Cov_h_mix) / 128.0) * np.eye(128))
    E_phi_mix = 0.0
    E_h_phi_mix = np.zeros(128)
    for i in range(20):
        mu_si = mu_s0 + d_mu_s[i]
        mu_u = float(W_diff[k] @ E_h_list[i] + b_diff[k])
        sig_u = np.sqrt(max(float(W_diff[k] @ Cov_h_list[i] @ W_diff[k]), 1e-12))
        vk = fc1_w.T @ (p_act_list[i] * W_diff[k])
        rho = np.clip((fc1_w @ (Sig_g_w @ vk)) / (sd_s0 * sig_u + 1e-12), -0.9999, 0.9999)
        p_vals = phi_lse(mu_u + sig_u * z_pts)
        E_p_i = float(np.sum(w_pts * p_vals))
        E_hp_i = rcm(mu_si[:, None] + (sd_s0 * rho)[:, None] * z_pts[None, :],
                     (sd_s0 * np.sqrt(np.maximum(1.0 - rho**2, 0.0)))[:, None]) @ (w_pts * p_vals)
        E_phi_mix += pi[i] * E_p_i
        E_h_phi_mix += pi[i] * E_hp_i
    w_k = Cov_inv @ (E_h_phi_mix - E_h_mix * E_phi_mix)
    b_k = E_phi_mix - float(w_k @ E_h_mix)
    W_phi[k] = w_k
    b_phi[k] = b_k

new_fc2_w = (W_mean + W_phi).astype(np.float64)
new_fc2_b = (b_mean + b_phi).astype(np.float64)
new_fc2_w -= new_fc2_w.mean(axis=0, keepdims=True)
new_fc2_b -= new_fc2_b.mean()

np.savez("/work/answer.npz", new_fc2_w=new_fc2_w, new_fc2_b=new_fc2_b)

# Verify saved file and compare with cand_ref_sp8sh_l15_o3 & cand_ref_sp8sh_T10_o0
ans = np.load("/work/answer.npz")
print("Keys in /work/answer.npz:", list(ans.keys()))
for k in ans.keys():
    arr = ans[k]
    print(f"  {k}: shape={arr.shape}, dtype={arr.dtype}, finite={np.all(np.isfinite(arr))}, max_abs={np.max(np.abs(arr)):.6f}, norm={np.linalg.norm(arr):.4f}")

ref_o3 = np.load("/work/cand_ref_sp8sh_l15_o3.npz")
ref_o0 = np.load("/work/cand_ref_sp8sh_T10_o0.npz")
print(f"Max diff vs cand_ref_sp8sh_l15_o3: W={np.max(np.abs(new_fc2_w - ref_o3['new_fc2_w'])):.2e}, b={np.max(np.abs(new_fc2_b - ref_o3['new_fc2_b'])):.2e}")
print(f"Cosine(W_ans, W_o0): {float(np.sum(new_fc2_w*ref_o0['new_fc2_w'])/(np.linalg.norm(new_fc2_w)*np.linalg.norm(ref_o0['new_fc2_w']))):.5f}")

# Summarize how much of W_phi lies outside span(fc2_w) and which fc1 units contribute most to W_phi!
_, _, vt_wc = np.linalg.svd(Wc, full_matrices=False)
P_wc = vt_wc[:19].T @ vt_wc[:19]
W_phi_c = W_phi - W_phi.mean(axis=0, keepdims=True)
print(f"\nW_phi_c norm={np.linalg.norm(W_phi_c):.4f}: in span(fc2_w)={np.linalg.norm(W_phi_c @ P_wc):.4f} ({np.linalg.norm(W_phi_c @ P_wc)**2/np.linalg.norm(W_phi_c)**2*100:.1f}% energy), orthogonal 109D={np.linalg.norm(W_phi_c - W_phi_c @ P_wc):.4f} ({np.linalg.norm(W_phi_c - W_phi_c @ P_wc)**2/np.linalg.norm(W_phi_c)**2*100:.1f}% energy)")

# Per-row summary of new_fc2_w and new_fc2_b
print("\n--- Final /work/answer.npz per-class summary ---")
for k, (a, b) in enumerate(pairs):
    print(f"  Class {k} ({a:2d},{b:2d}): |w|={np.linalg.norm(new_fc2_w[k]):.3f} (|W_mean|={np.linalg.norm(W_mean[k]):.3f}, |W_phi_c|={np.linalg.norm(W_phi_c[k]):.3f}) | b={new_fc2_b[k]:+.4f}")

# Inspect top 8 fc1 units with largest W_phi_c contribution vs W_mean contribution (for hidden-unit writeup!)
phi_col = np.linalg.norm(W_phi_c, axis=0)
mean_col = np.linalg.norm(W_mean, axis=0)
print("\n--- Top 6 fc1 units driving W_phi_c (ReLU curvature / nonlinear logsumexp reconstruction) ---")
for j in np.argsort(-phi_col)[:6]:
    top_c = np.argsort(-W_phi_c[:, j])[:3]
    print(f"  h[{j:3d}]: |W_phi|={phi_col[j]:.3f} |W_mean|={mean_col[j]:.3f} p_act={p_act0[j]:.2f} fc1_b={fc1_b[j]:+.3f} | top+ classes: {[(int(c), round(float(W_phi_c[c,j]),3)) for c in top_c]}")
print("\n--- Top 6 fc1 units driving W_mean (shared between-class features) ---")
for j in np.argsort(-mean_col)[:6]:
    top_c = np.argsort(-W_mean[:, j])[:2]
    bot_c = np.argsort(W_mean[:, j])[:2]
    print(f"  h[{j:3d}]: |W_mean|={mean_col[j]:.3f} |W_phi|={phi_col[j]:.3f} p_act={p_act0[j]:.2f} fc1_b={fc1_b[j]:+.3f} | +:{[(int(c), round(float(W_mean[c,j]),2)) for c in top_c]} -:{[(int(c), round(float(W_mean[c,j]),2)) for c in bot_c]}")
