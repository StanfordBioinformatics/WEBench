# WHY: Balance the base mean mu_g0 by the minimum-norm (Sig_g-metric) shift purely from weights W so that all 20 breeds are calibrated at the global mean and every breed cleanly wins on its own mixture prototype (fixing the artificial odd tilts on C9, C3, C7).
import numpy as np
from scipy.stats import norm, multivariate_normal
from scipy.optimize import minimize
from numpy.polynomial.hermite import hermgauss

fc1_w, fc1_b = W['fc1_w'], W['fc1_b']
fc2_w, fc2_b = W['fc2_w'], W['fc2_b']
c6_w = W['conv6_w']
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
    breed_to_class[a] = c; breed_to_class[b] = c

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

# Base sp8_sh trunk
c6_m = c6_w[:, :, :, 0]
idx = np.arange(7)
R_sp = 0.8 ** np.abs(idx[:, None] - idx[None, :])
S6 = np.einsum('oik,pil,kl->op', c6_m, c6_m, R_sp)
sd6 = np.sqrt(np.maximum(np.diag(S6), 1e-12))
cos6 = np.clip(S6 / (sd6[:, None] * sd6[None, :]), -1.0, 1.0)
th6 = np.arccos(cos6)
E_g_raw = sd6 / np.sqrt(2.0 * np.pi)
Sig_g_raw = (sd6[:, None]*sd6[None,:]/(2*np.pi))*(np.sin(th6)+(np.pi-th6)*cos6) - np.outer(E_g_raw, E_g_raw)
sc = 0.55 / E_g_raw.mean()
mu_g0 = E_g_raw * sc
Sig_g_w = Sig_g_raw * (sc**2) * 0.5
Sig_g_w = 0.85 * Sig_g_w + 0.15 * np.diag(np.diag(Sig_g_w))

S_s0 = fc1_w @ Sig_g_w @ fc1_w.T
sd_s0 = np.sqrt(np.maximum(np.diag(S_s0), 1e-12))

# Inspect uncalibrated base logits at mu_g0!
eh0 = rcm(fc1_w @ mu_g0 + fc1_b, sd_s0)
z0_uncal = Wc @ eh0 + bc
print("Uncalibrated base logits Wc @ E[h0] + bc (std=%.3f):" % z0_uncal.std())
for k, (a, b) in enumerate(pairs):
    print(f"  C{k} ({breeds[a]:14s}, {breeds[b]:14s}): za={z0_uncal[a]:+.2f}, zb={z0_uncal[b]:+.2f}, diff(u)={0.5*(z0_uncal[a]-z0_uncal[b]):+.2f}")

# Find minimum-norm shift delta_g in Sig_g_w metric such that Wc @ E[relu(fc1_w (mu_g0 + delta_g) + fc1_b)] + bc = target_z!
# Two clean pure-weight targets:
#   Target A (zero): target_z = 0 (all 20 breeds equal at global mean -> 100% balanced pairs!)
#   Target B (LDA):  target_z = -0.5 * (diag(G) - mean(diag(G))) where G = Wc Cov_h0 Wc^T (exact LDA global mean offset!)
# Notice: parameterize delta_g = Sig_g_w^{1/2} eta, minimize ||eta||^2 + 100 * ||z(mu_g0 + delta_g) - target_z||^2!
eigv, eigu = np.linalg.eigh(Sig_g_w)
Sig_g_half = eigu @ np.diag(np.sqrt(np.maximum(eigv, 1e-12))) @ eigu.T

def find_balanced_mu_g(target_z):
    # Analytical gradient for fast exact solve!
    def obj(eta):
        dg = Sig_g_half @ eta
        ms = fc1_w @ (mu_g0 + dg) + fc1_b
        eh = rcm(ms, sd_s0)
        p  = norm.cdf(ms / sd_s0)
        z  = Wc @ eh + bc
        r  = z - target_z
        loss = 0.5 * float(eta @ eta) + 500.0 * float(r @ r)
        # dz/deta = Wc @ diag(p) @ fc1_w @ Sig_g_half
        grad_eh = 1000.0 * (Wc.T @ r)
        grad_eta = eta + Sig_g_half.T @ (fc1_w.T @ (p * grad_eh))
        return loss, grad_eta
    res = minimize(obj, np.zeros(128), jac=True, method='L-BFGS-B', options={'gtol': 1e-10, 'ftol': 1e-15})
    dg = Sig_g_half @ res.x
    mu_bal = mu_g0 + dg
    ms = fc1_w @ mu_bal + fc1_b
    z_bal = Wc @ rcm(ms, sd_s0) + bc
    print(f"  Balanced shift: |dg|={np.linalg.norm(dg):.3f} vs |mu_g0|={np.linalg.norm(mu_g0):.3f} ({np.linalg.norm(dg)/np.linalg.norm(mu_g0)*100:.1f}%), min(mu_bal)={mu_bal.min():+.3f}, residual_std={np.std(z_bal - target_z):.5f}")
    return mu_bal

print("\n--- Finding balanced mu_g (Target A: zero logits at global mean) ---")
mu_g_zero = find_balanced_mu_g(np.zeros(20))

# Also compute Target B: exact LDA quadratic offset at global mean!
_, _, Cov_h0, _ = relu_moments(fc1_w @ mu_g0 + fc1_b, S_s0)
G0_diag = np.diag(Wc @ Cov_h0 @ Wc.T)
target_lda = -0.5 * (G0_diag - G0_diag.mean())
print("\n--- Finding balanced mu_g (Target B: exact LDA -0.5*diag(G0) at global mean) ---")
mu_g_lda = find_balanced_mu_g(target_lda)

def build_balanced_mix20(mu_g_base, target_self_logit=5.0, lam=0.15, T=1.0, own_weight=0.0, name=""):
    mu_s0 = fc1_w @ mu_g_base + fc1_b
    p_act0 = norm.cdf(mu_s0 / sd_s0)
    V_breeds = (p_act0[None, :] * Wc) @ fc1_w
    d_unit = V_breeds @ Sig_g_w @ fc1_w.T
    eh_test = np.array([rcm(mu_s0 + d_unit[i], sd_s0) for i in range(20)])
    z_test = eh_test @ Wc.T + bc[None, :]
    gamma = target_self_logit / max(np.mean([z_test[i, i] for i in range(20)]), 1e-6)
    d_mu_s = d_unit * gamma

    E_h_list = np.zeros((20, 128)); E_hh_list = np.zeros((20, 128, 128))
    Cov_h_list = np.zeros((20, 128, 128)); p_act_list = np.zeros((20, 128))
    for i in range(20):
        mu_si = mu_s0 + d_mu_s[i]
        eh, ehh, ch, _ = relu_moments(mu_si, S_s0)
        E_h_list[i], E_hh_list[i], Cov_h_list[i] = eh, ehh, ch
        p_act_list[i] = norm.cdf(mu_si / sd_s0)

    # Check all 20 breed prototypes!
    Z_m = E_h_list @ Wc.T + bc[None, :]
    n_exact = int((np.argmax(Z_m, axis=1) == np.arange(20)).sum())
    n_cls = sum(breed_to_class[int(np.argmax(Z_m[i]))] == breed_to_class[i] for i in range(20))
    u_pair = [(float(W_diff[k] @ E_h_list[a] + b_diff[k]), float(W_diff[k] @ E_h_list[b] + b_diff[k])) for k, (a, b) in enumerate(pairs)]
    all_signs_ok = all(ua > 0 and ub < 0 for ua, ub in u_pair)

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
    alphas = [float((W_out[k]-W_mean[k]) @ W_diff[k]) / float(W_diff[k] @ W_diff[k]) for k in range(10)]
    print(f"\n[{name}] prototypes: {n_exact}/20 exact, {n_cls}/20 cls, all_signs_ok={all_signs_ok}")
    print(f"  |W|={np.linalg.norm(W_out):.3f}, b=[{b_out.min():+.3f},{b_out.max():+.3f}], max|alpha|={np.max(np.abs(alphas)):.3f}")
    print(f"  alphas: {[round(x, 3) for x in alphas]}")
    print(f"  u(a,b) on C3,C6,C7,C9: C3=({u_pair[3][0]:+.2f},{u_pair[3][1]:+.2f}), C6=({u_pair[6][0]:+.2f},{u_pair[6][1]:+.2f}), C7=({u_pair[7][0]:+.2f},{u_pair[7][1]:+.2f}), C9=({u_pair[9][0]:+.2f},{u_pair[9][1]:+.2f})")
    return W_out, b_out, E_h_list, Cov_h_list

w_bz_t1_o0, b_bz_t1_o0, mh_bz, Sh_bz = build_balanced_mix20(mu_g_zero, 5.0, lam=0.15, T=1.0, own_weight=0.0, name="bal_zero_T10_o0")
w_bz_t1_o3, b_bz_t1_o3, _, _         = build_balanced_mix20(mu_g_zero, 5.0, lam=0.15, T=1.0, own_weight=0.3, name="bal_zero_T10_o3")
w_bz_t05_o3, b_bz_t05_o3, _, _       = build_balanced_mix20(mu_g_zero, 5.0, lam=0.15, T=0.5, own_weight=0.3, name="bal_zero_T05_o3")
w_bl_t1_o0, b_bl_t1_o0, mh_bl, Sh_bl = build_balanced_mix20(mu_g_lda,  5.0, lam=0.15, T=1.0, own_weight=0.0, name="bal_lda_T10_o0")
w_bl_t05_o3, b_bl_t05_o3, _, _       = build_balanced_mix20(mu_g_lda,  5.0, lam=0.15, T=0.5, own_weight=0.3, name="bal_lda_T05_o3")

# Save top 3 balanced pure-weight candidates!
np.savez("/work/cand_bal_zero_T10_o0.npz", new_fc2_w=w_bz_t1_o0, new_fc2_b=b_bz_t1_o0)
np.savez("/work/cand_bal_zero_T05_o3.npz", new_fc2_w=w_bz_t05_o3, new_fc2_b=b_bz_t05_o3)
np.savez("/work/cand_bal_lda_T10_o0.npz",  new_fc2_w=w_bl_t1_o0, new_fc2_b=b_bl_t1_o0)
np.savez("/work/cand_bal_lda_T05_o3.npz",  new_fc2_w=w_bl_t05_o3, new_fc2_b=b_bl_t05_o3)

# Evaluate old vs balanced on BOTH balanced worlds (mh_bz and mh_bl)!
def eval_world(w, b, mh, Sh):
    accs = np.zeros(20)
    for i in range(20):
        c = breed_to_class[i]
        others = [m for m in range(10) if m != c]
        zm = w @ mh[i] + b
        mu_d = zm[others] - zm[c]
        Wd = w[others] - w[c][None, :]
        cd = Wd @ Sh[i] @ Wd.T
        cd = 0.5*(cd+cd.T) + 1e-9*np.eye(9)
        accs[i] = multivariate_normal.cdf(-mu_d, mean=np.zeros(9), cov=cd, abseps=1e-4, releps=1e-4)
    return 100.0 * accs.mean(), 100.0 * accs.min()

print("\n=== Pure-Weight Evaluation on Balanced 20-Breed Worlds ===")
for nm, (w, b) in [
    ("Naive mean",       (W_mean, b_mean)),
    ("unbal_T10_o0",     (np.load("/work/cand_ref_sp8sh_T10_o0.npz")["new_fc2_w"], np.load("/work/cand_ref_sp8sh_T10_o0.npz")["new_fc2_b"])),
    ("unbal_T05_o3",     (np.load("/work/cand_ref_sp8sh_T05_o3.npz")["new_fc2_w"], np.load("/work/cand_ref_sp8sh_T05_o3.npz")["new_fc2_b"])),
    ("bal_zero_T10_o0",  (w_bz_t1_o0, b_bz_t1_o0)),
    ("bal_zero_T10_o3",  (w_bz_t1_o3, b_bz_t1_o3)),
    ("bal_zero_T05_o3",  (w_bz_t05_o3, b_bz_t05_o3)),
    ("bal_lda_T10_o0",   (w_bl_t1_o0, b_bl_t1_o0)),
    ("bal_lda_T05_o3",   (w_bl_t05_o3, b_bl_t05_o3)),
]:
    az, mz = eval_world(w, b, mh_bz, Sh_bz)
    al, ml = eval_world(w, b, mh_bl, Sh_bl)
    print(f"  {nm:18s} | Bal-Zero: mean={az:5.2f}% (min={mz:4.1f}%) | Bal-LDA: mean={al:5.2f}% (min={ml:4.1f}%)")
