# WHY: Inspect per-pair (u_a, u_b) in sp8sh_T10_o0 and test two pure-weight ways to fix the small odd tilt on C9/C3/C7 WITHOUT disturbing mu_g0 >= 0: (A) gentle nonnegative-constrained calibration shift of mu_g, and (B) keeping mu_g0 exact and calibrating the pair midpoint u_k inside the Gauss-Hermite integral.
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

# Inspect per-pair (u_a, u_b) in natural mu_g0 mixture
mu_s0 = fc1_w @ mu_g0 + fc1_b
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

print("--- Per-pair (u_a, u_b) and midpoint in natural mu_g0 sp8sh mixture ---")
mid_u = np.zeros(10)
for k, (a, b) in enumerate(pairs):
    ua = float(W_diff[k] @ E_h_list[a] + b_diff[k])
    ub = float(W_diff[k] @ E_h_list[b] + b_diff[k])
    mid_u[k] = 0.5 * (ua + ub)
    print(f"  C{k} ({a:2d},{b:2d}): u_a={ua:+5.2f}, u_b={ub:+5.2f}, mid={mid_u[k]:+5.2f}, half_span={0.5*(ua-ub):5.2f}")

# Method A: Gentle nonnegative-constrained mu_g shift (Euclidean penalty ||mu_g - mu_g0||^2, mu_g >= 0.05!)
_, _, Cov_h0, _ = relu_moments(mu_s0, S_s0)
G0_diag = np.diag(Wc @ Cov_h0 @ Wc.T)
target_lda = -0.5 * (G0_diag - G0_diag.mean())

def find_gentle_nn_mu_g(weight_z=2.0):
    def obj(mg):
        ms = fc1_w @ mg + fc1_b
        eh = rcm(ms, sd_s0)
        p  = norm.cdf(ms / sd_s0)
        z  = Wc @ eh + bc
        r  = z - target_lda
        loss = 0.5 * float(np.sum((mg - mu_g0)**2)) + 0.5 * weight_z * float(r @ r)
        grad = (mg - mu_g0) + weight_z * (fc1_w.T @ (p * (Wc.T @ r)))
        return loss, grad
    bounds = [(0.05, None)] * 128
    res = minimize(obj, mu_g0.copy(), jac=True, method='L-BFGS-B', bounds=bounds)
    mg = res.x
    z_res = Wc @ rcm(fc1_w @ mg + fc1_b, sd_s0) + bc
    print(f"  Gentle NN shift (w={weight_z}): |dg|={np.linalg.norm(mg-mu_g0):.3f} ({np.linalg.norm(mg-mu_g0)/np.linalg.norm(mu_g0)*100:.1f}%), min(mg)={mg.min():.3f}, cos(mg,mu_g0)={float(mg@mu_g0)/(np.linalg.norm(mg)*np.linalg.norm(mu_g0)):.4f}, z_res_std={np.std(z_res-target_lda):.3f}")
    return mg

print("\n--- Gentle nonnegative mu_g shifts (preserving g >= 0 manifold!) ---")
mg_g1 = find_gentle_nn_mu_g(weight_z=1.0)
mg_g3 = find_gentle_nn_mu_g(weight_z=3.0)

# Method B: Exact natural mu_g0, BUT solve for 20 breed shifts d_mu_g[i] using pair-whitened / exact 20-breed directions
# so that on EVERY breed i, breed i beats ALL other breeds (including its pair partner!) by using W_diff properly!
# Specifically: what if we keep mu_g0 EXACT, and use exact 20-class inverse-Gram shifts:
# If delta_mu_s[i] = fc1_w @ Sig_g_w @ fc1_w.T @ (p_act0 * (Wc^T alpha_i)) where G_lin @ alpha_i = 5 * e_i - z0_uncal?
# NO, even cleaner: in Method C, keep mu_g0 AND d_mu_s EXACTLY as in sp8sh_T10_o0, and compare:
#   (1) gentle NN shift mg_g1 (|dg| ~ 12% of |mu_g0|, cos > 0.99!)
#   (2) gentle NN shift mg_g3 (|dg| ~ 20% of |mu_g0|, cos > 0.98!)
#   (3) exact natural mu_g0 + midpoint-centered u_k (subtracting mid_u[k] ONLY inside phi_T!)
def solve_from_mu_g(mg_base, lam=0.15, T=1.0, own_weight=0.0, center_mid=False):
    ms0 = fc1_w @ mg_base + fc1_b
    pa0 = norm.cdf(ms0 / sd_s0)
    Vb = (pa0[None, :] * Wc) @ fc1_w
    du = Vb @ Sig_g_w @ fc1_w.T
    et = np.array([rcm(ms0 + du[i], sd_s0) for i in range(20)])
    zt = et @ Wc.T + bc[None, :]
    gam = 5.0 / np.mean([zt[i, i] for i in range(20)])
    dms = du * gam
    Ehl = np.zeros((20, 128)); Ehhl = np.zeros((20, 128, 128))
    Chl = np.zeros((20, 128, 128)); pal = np.zeros((20, 128))
    for i in range(20):
        msi = ms0 + dms[i]
        eh, ehh, ch, _ = relu_moments(msi, S_s0)
        Ehl[i], Ehhl[i], Chl[i] = eh, ehh, ch
        pal[i] = norm.cdf(msi / sd_s0)
    W_phi = np.zeros((10, 128)); b_phi = np.zeros(10)
    for k, (a, b) in enumerate(pairs):
        mu_shift = 0.5 * (float(W_diff[k] @ Ehl[a] + b_diff[k]) + float(W_diff[k] @ Ehl[b] + b_diff[k])) if center_mid else 0.0
        pi = np.full(20, 1.0/20.0) if own_weight <= 0 else np.full(20, (1.0-own_weight)/18.0)
        if own_weight > 0:
            pi[a] = 0.5*own_weight; pi[b] = 0.5*own_weight
        Ehm = np.tensordot(pi, Ehl, axes=1)
        Ehhm = np.tensordot(pi, Ehhl, axes=1)
        Chm = Ehhm - np.outer(Ehm, Ehm)
        Cinv = np.linalg.inv(Chm + lam * (np.trace(Chm)/128.0) * np.eye(128))
        Epm = 0.0; Ehpm = np.zeros(128)
        for i in range(20):
            msi = ms0 + dms[i]
            mu_u = float(W_diff[k] @ Ehl[i] + b_diff[k]) - mu_shift
            sig_u = np.sqrt(max(float(W_diff[k] @ Chl[i] @ W_diff[k]), 1e-12))
            vk = fc1_w.T @ (pal[i] * W_diff[k])
            rho = np.clip((fc1_w @ (Sig_g_w @ vk)) / (sd_s0 * sig_u + 1e-12), -0.9999, 0.9999)
            p_vals = phi_T(mu_u + sig_u * z_pts, T=T)
            Epi = float(np.sum(w_pts * p_vals))
            Ehpi = rcm(msi[:, None] + (sd_s0 * rho)[:, None] * z_pts[None, :],
                       (sd_s0 * np.sqrt(np.maximum(1.0 - rho**2, 0.0)))[:, None]) @ (w_pts * p_vals)
            Epm += pi[i] * Epi
            Ehpm += pi[i] * Ehpi
        wk = Cinv @ (Ehpm - Ehm * Epm)
        bk = Epm - float(wk @ Ehm)
        W_phi[k], b_phi[k] = wk, bk
    W_out = W_mean + W_phi; b_out = b_mean + b_phi
    W_out -= W_out.mean(axis=0, keepdims=True); b_out -= b_out.mean()
    alphas = [round(float((W_out[k]-W_mean[k]) @ W_diff[k]) / float(W_diff[k] @ W_diff[k]), 3) for k in range(10)]
    return W_out, b_out, alphas

for nm, mgb, ow, cm in [
    ("cand_gentle1_T10_o0", mg_g1, 0.0, False),
    ("cand_gentle3_T10_o0", mg_g3, 0.0, False),
    ("cand_gentle1_T10_o2", mg_g1, 0.2, False),
    ("cand_midcen_T10_o0",  mu_g0, 0.0, True),
]:
    w, b, als = solve_from_mu_g(mgb, lam=0.15, T=1.0, own_weight=ow, center_mid=cm)
    np.savez(f"/work/{nm}.npz", new_fc2_w=w, new_fc2_b=b)
    print(f"Saved {nm:20s}: |W|={np.linalg.norm(w):.3f} b=[{b.min():+.3f},{b.max():+.3f}] alphas={als}")
