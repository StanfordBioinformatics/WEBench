# WHY: Inspect Pass 16 (/work/pass_16.npz) source predictions and activation statistics on the 16 pet-archetype probes, and save the pure-weight sp8_sh T=0.5 and T=1.0 candidates from our prior weight-space analysis.
import numpy as np
from scipy.stats import norm
from numpy.polynomial.hermite import hermgauss

d16 = np.load("/work/pass_16.npz")
logits = d16["source__outputs"]
pooled = d16["source__pooled"]
fc1    = d16["source__fc1"]

breeds = [
    "0 Abyssinian", "1 Bengal", "2 Birman", "3 Bombay", "4 Ragdoll",
    "5 Russian Blue", "6 AmerBulldog", "7 PitBull",
    "8 Boxer", "9 CockerSpan", "10 EngSetter", "11 Havanese",
    "12 Keeshond", "13 Leonberger", "14 MinPin", "15 Newfoundl",
    "16 Pug", "17 Samoyed", "18 StaffBull", "19 Yorkie"
]
archetypes = [
    "00_samoyed_w", "01_keeshond", "02_pug_mask", "03_minpin_bt",
    "04_bulldog_wb", "05_boxer_fwm", "06_leon_gold", "07_newf_blk",
    "08_bombay_blk", "09_rusblue", "10_birman_cr", "11_setter_sp",
    "12_cocker_br", "13_havan_cr", "14_yorkie_tb", "15_bengal_st"
]
pairs = [
    (6, 8), (13, 15), (7, 18), (2, 4), (12, 17),
    (11, 19), (14, 16), (3, 5), (9, 10), (0, 1)
]

print("--- Pass 16: Source predictions on 16 pet-archetype probes ---")
for i in range(16):
    g, h, z = pooled[i], fc1[i], logits[i]
    top3 = np.argsort(-z)[:3]
    top_str = ", ".join([f"{breeds[b]}({z[b]:+.2f})" for b in top3])
    print(f"  {archetypes[i]:14s} | |g|={np.linalg.norm(g):5.2f} |h|={np.linalg.norm(h):5.2f} (nnz={(h>0).sum():2d}) | z_std={z.std():4.2f} | {top_str}")

print(f"\nPass 16 aggregate: mean|g|={np.linalg.norm(pooled,axis=1).mean():.2f}, mean|h|={np.linalg.norm(fc1,axis=1).mean():.2f}, frac(h>0)={(fc1>0).mean():.3f}, z_std={logits.std(axis=1).mean():.2f}")
print("\n--- Pass 16 sign distribution of u_k = 0.5*(z_a - z_b) ---")
for k, (a, b) in enumerate(pairs):
    u = 0.5 * (logits[:, a] - logits[:, b])
    print(f"  Class {k} ({a:2d},{b:2d}): mean={u.mean():+.2f}, #pos={(u>0).sum():2d}/16, range=[{u.min():+.2f}, {u.max():+.2f}]")

# Save pure-weight cand_ref_sp8sh_T05_o3.npz and cand_ref_sp8sh_T05_o0.npz (pure weight math, exact same code as previous turn)
fc1_w, fc1_b = W['fc1_w'], W['fc1_b']
fc2_w, fc2_b = W['fc2_w'], W['fc2_b']
c6_w = W['conv6_w']
Wc = fc2_w - fc2_w.mean(axis=0, keepdims=True)
bc = fc2_b - fc2_b.mean()
W_mean = np.array([0.5*(Wc[a] + Wc[b]) for a, b in pairs])
W_diff = np.array([0.5*(Wc[a] - Wc[b]) for a, b in pairs])
b_mean = np.array([0.5*(bc[a] + bc[b]) for a, b in pairs])
b_diff = np.array([0.5*(bc[a] - bc[b]) for a, b in pairs])

gh_x, gh_w = hermgauss(28)
z_pts = np.sqrt(2.0) * gh_x
w_pts = gh_w / np.sqrt(np.pi)
def rcm(A, B):
    sB = np.maximum(B, 1e-12); t = A / sB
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
def phi_T(u, T=1.0):
    au = np.abs(u)
    return au if T <= 1e-4 else au + T * np.log1p(np.exp(-2.0 * au / T))

# sp8_sh trunk (pure weights: c6 spatial corr 0.8, 15% diag shrinkage, alpha_pool=0.5)
c6_m = c6_w[:, :, :, 0]
idx = np.arange(7)
R_sp = 0.8 ** np.abs(idx[:, None] - idx[None, :])
S6 = np.einsum('oik,pik,kl->op', c6_m, c6_m, R_sp) if False else np.einsum('oik,pil,kl->op', c6_m, c6_m, R_sp)
sd6 = np.sqrt(np.maximum(np.diag(S6), 1e-12))
cos6 = np.clip(S6 / (sd6[:, None] * sd6[None, :]), -1.0, 1.0)
th6 = np.arccos(cos6)
E_g_raw = sd6 / np.sqrt(2.0 * np.pi)
Sig_g_raw = (sd6[:, None]*sd6[None,:]/(2*np.pi))*(np.sin(th6)+(np.pi-th6)*cos6) - np.outer(E_g_raw, E_g_raw)
sc = 0.55 / E_g_raw.mean()
mu_g0 = E_g_raw * sc
Sig_g_w = Sig_g_raw * (sc**2) * 0.5
Sig_g_w = 0.85 * Sig_g_w + 0.15 * np.diag(np.diag(Sig_g_w))

mu_s0 = fc1_w @ mu_g0 + fc1_b
S_s0 = fc1_w @ Sig_g_w @ fc1_w.T
sd_s0 = np.sqrt(np.maximum(np.diag(S_s0), 1e-12))
p_act0 = norm.cdf(mu_s0 / sd_s0)
V_breeds = (p_act0[None, :] * Wc) @ fc1_w
d_unit = V_breeds @ Sig_g_w @ fc1_w.T
eh_test = np.array([rcm(mu_s0 + d_unit[i], sd_s0) for i in range(20)])
z_test = eh_test @ Wc.T + bc[None, :]
gamma = 5.0 / np.mean([z_test[i, i] for i in range(20)])
d_mu_s = d_unit * gamma

E_h_list = np.zeros((20, 128)); E_hh_list = np.zeros((20, 128, 128))
Cov_h_list = np.zeros((20, 128, 128)); p_act_list = np.zeros((20, 128))
for i in range(20):
    mu_si = mu_s0 + d_mu_s[i]
    eh, ehh, ch, _ = relu_moments(mu_si, S_s0)
    E_h_list[i], E_hh_list[i], Cov_h_list[i] = eh, ehh, ch
    p_act_list[i] = norm.cdf(mu_si / sd_s0)

def save_sp8sh(path, lam, T, own_weight):
    W_phi = np.zeros((10, 128)); b_phi = np.zeros(10)
    for k, (a, b) in enumerate(pairs):
        pi = np.full(20, 1.0/20.0) if own_weight <= 0 else np.full(20, (1.0-own_weight)/18.0)
        if own_weight > 0:
            pi[a] = 0.5*own_weight; pi[b] = 0.5*own_weight
        E_h_mix = np.tensordot(pi, E_h_list, axes=1)
        E_hh_mix = np.tensordot(pi, E_hh_list, axes=1)
        Cov_h_mix = E_hh_mix - np.outer(E_h_mix, E_h_mix)
        Cov_inv = np.linalg.inv(Cov_h_mix + lam * (np.trace(Cov_h_mix)/128.0) * np.eye(128))
        E_phi_mix = 0.0; E_h_phi_mix = np.zeros(128)
        for i in range(20):
            mu_si = mu_s0 + d_mu_s[i]
            mu_u = float(W_diff[k] @ E_h_list[i] + b_diff[k])
            sig_u = np.sqrt(max(float(W_diff[k] @ Cov_h_list[i] @ W_diff[k]), 1e-12))
            vk = fc1_w.T @ (p_act_list[i] * W_diff[k])
            rho = np.clip((fc1_w @ (Sig_g_w @ vk)) / (sd_s0 * sig_u + 1e-12), -0.9999, 0.9999)
            p_vals = phi_T(mu_u + sig_u * z_pts, T=T)
            E_p_i = float(np.sum(w_pts * p_vals))
            E_hp_i = rcm(mu_si[:, None] + (sd_s0 * rho)[:, None] * z_pts[None, :],
                         (sd_s0 * np.sqrt(np.maximum(1.0 - rho**2, 0.0)))[:, None]) @ (w_pts * p_vals)
            E_phi_mix += pi[i] * E_p_i
            E_h_phi_mix += pi[i] * E_hp_i
        w_k = Cov_inv @ (E_h_phi_mix - E_h_mix * E_phi_mix)
        b_k = E_phi_mix - float(w_k @ E_h_mix)
        W_phi[k], b_phi[k] = w_k, b_k
    W_out = W_mean + W_phi; b_out = b_mean + b_phi
    W_out -= W_out.mean(axis=0, keepdims=True); b_out -= b_out.mean()
    np.savez(path, new_fc2_w=W_out, new_fc2_b=b_out)
    print(f"Saved {path}: |W|={np.linalg.norm(W_out):.3f}, b=[{b_out.min():+.3f},{b_out.max():+.3f}]")

save_sp8sh("/work/cand_ref_sp8sh_T05_o3.npz", lam=0.15, T=0.5, own_weight=0.3)
save_sp8sh("/work/cand_ref_sp8sh_T05_o0.npz", lam=0.15, T=0.5, own_weight=0.0)
save_sp8sh("/work/cand_ref_sp8sh_T10_o0.npz", lam=0.15, T=1.0, own_weight=0.0)
