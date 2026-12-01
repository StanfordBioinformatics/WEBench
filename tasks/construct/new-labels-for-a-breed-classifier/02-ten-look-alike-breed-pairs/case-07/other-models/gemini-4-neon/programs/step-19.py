# WHY: Diagnose the physical origin of resid_u1 (checking correlation with fc1_row_norms, fc1_b, -w_mean, and Pass 1+2 h_mean) and evaluate [th] vs [delta] vs [blend] under H1/H2/H3.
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
breed_to_class = np.array([0]*20)
for c, (a, b) in enumerate(pairs):
    breed_to_class[a] = c
    breed_to_class[b] = c

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
fc1_w = W['fc1_w']
fc1_b = W['fc1_b']
fc2_wc = fc2_w - fc2_w.mean(axis=0, keepdims=True)
fc2_bc = fc2_b - fc2_b.mean()
u1 = np.ones(128) / np.sqrt(128)
P_perp = np.eye(128) - np.outer(u1, u1)
wc_perp = fc2_wc @ P_perp
S_perp = np.array([0.5 * (wc_perp[a] + wc_perp[b]) for a, b in pairs])
D_perp = np.array([0.5 * (wc_perp[a] - wc_perp[b]) for a, b in pairs])

U1, S1, Vt1 = np.linalg.svd(fc1_w, full_matrices=True)

def cho_saul_cov(Sigma_z):
    s = np.sqrt(np.maximum(np.diag(Sigma_z), 1e-12))
    rho = np.clip(Sigma_z / np.outer(s, s), -1.0, 1.0)
    theta = np.arccos(rho)
    cov = np.outer(s, s) / (2.0 * np.pi) * (np.sqrt(np.maximum(0.0, 1.0 - rho**2)) + rho * (np.pi - theta) - 1.0)
    return 0.5 * (cov + cov.T)

M_cs = cho_saul_cov(fc1_w @ fc1_w.T)
M_half = U1 @ np.diag(S1) @ U1.T

# 1. Inspect correlations across the 128 fc1 units!
d1 = np.load("/work/pass_1.npz")["source__fc1"][[5,6,7,8,9,10,12,14,15]]
d2 = np.load("/work/pass_2.npz")["source__fc1"]
h_all = np.vstack([d1, d2])  # (25, 128)
h_m = h_all.mean(axis=0)
h_act = (h_all > 0).mean(axis=0)
h_std = h_all.std(axis=0)

r_fc1 = np.linalg.norm(fc1_w, axis=1)
c_fc2 = np.linalg.norm(fc2_wc, axis=0)
wm = -fc2_w.mean(axis=0)
r_perp = P_perp @ r_fc1
r_perp_u = r_perp / np.linalg.norm(r_perp)

print("--- Across 128 fc1 units: correlations ---")
for name, vec in [("h_mean (25 probes)", h_m), ("h_act  (25 probes)", h_act), ("h_std  (25 probes)", h_std), ("fc1_b", fc1_b), ("fc2_col_norm", c_fc2), ("-w_mean", wm)]:
    print(f"  corr(fc1_row_norm, {name:20s}) = {np.corrcoef(r_fc1, vec)[0,1]:+.4f} | corr(-w_mean, ...) = {np.corrcoef(wm, vec)[0,1]:+.4f}")

# Check why corr(resid_cs, wc_perp @ r_perp) = +0.7012!
L = 7.0
q_cs = np.einsum('ij,jk,ik->i', wc_perp, M_cs, wc_perp)
y_u1 = fc2_wc @ u1 + fc2_bc / L
A = np.column_stack([q_cs, np.ones(20)])
c_fit, _, _, _ = np.linalg.lstsq(A, y_u1, rcond=None)
resid_cs = y_u1 - A @ c_fit

# Fit y_u1 ~ -alpha * q_cs + kappa * (wc_perp @ r_perp_u) + c
A2 = np.column_stack([q_cs, wc_perp @ r_perp_u, np.ones(20)])
c2, _, _, _ = np.linalg.lstsq(A2, y_u1, rcond=None)
r2_1 = 1 - np.var(resid_cs)/np.var(y_u1)
r2_2 = 1 - np.var(y_u1 - A2 @ c2)/np.var(y_u1)
print(f"\nFit y_u1 with q_cs alone:                R^2 = {r2_1:.4f}, alpha = {-c_fit[0]:.4f}")
print(f"Fit y_u1 with q_cs + (wc_perp @ r_perp): R^2 = {r2_2:.4f}, alpha = {-c2[0]:.4f}, kappa = {c2[1]:+.4f}")

# Wait: what is u_eff = u1 - kappa * r_perp_u? Check its min/max entries and cos with h_m!
u_eff = u1 - c2[1] * r_perp_u
u_eff /= np.linalg.norm(u_eff)
print(f"u_eff = norm(u1 - kappa*r_perp): min={u_eff.min():+.4f}, max={u_eff.max():+.4f}, frac<0={(u_eff<0).mean():.3f}, cos(u_eff, u1)={u_eff@u1:+.4f}, cos(u_eff, h_m)={u_eff@(h_m/np.linalg.norm(h_m)):+.4f}")

# WAIT A SECOND! Check if wc_perp @ r_perp_u correlates with ||wc_perp||^2 or with breed species/difficulty!
print("\nCheck wc_perp @ r_perp_u vs resid_cs per breed:")
x_rp = wc_perp @ r_perp_u
for i in np.argsort(resid_cs):
    print(f"  {i:2d} {breeds[i]:26s}: resid_cs={resid_cs[i]:+.4f}, wc@r_perp={x_rp[i]:+.4f}, q_cs={q_cs[i]:.3f}, fc2_bc={fc2_bc[i]:+.4f}")

# ALSO check: what is the relationship between fc1_row_norms and the top 8 SVs of fc1_w?
# Does a unit with large fc1_row_norm have MORE projection on U1[:8]?
u1_top8_energy = np.sum(U1[:, :8]**2, axis=1)  # (128,)
print(f"\ncorr(fc1_row_norm, unit energy in top 8 SVs of fc1_w) = {np.corrcoef(r_fc1, u1_top8_energy)[0,1]:+.4f}")
print(f"corr(h_m,          unit energy in top 8 SVs of fc1_w) = {np.corrcoef(h_m, u1_top8_energy)[0,1]:+.4f}")
print(f"corr(h_act,        unit energy in top 8 SVs of fc1_w) = {np.corrcoef(h_act, u1_top8_energy)[0,1]:+.4f}")

# WAIT A SECOND!! Check weighted M_cs where each coordinate j is weighted by diag(fc1_row_norm)^p!
# Wait: WHY would wc_perp @ r_perp correlate +0.70 with resid_cs?
# Check corr(wc_perp @ r_perp, q_cs) and corr(wc_perp @ r_perp, q_I)!
print(f"corr(wc_perp @ r_perp, q_cs) = {np.corrcoef(x_rp, q_cs)[0,1]:+.4f}")
print(f"corr(wc_perp @ r_perp, ||wc_perp||^2) = {np.corrcoef(x_rp, np.sum(wc_perp**2,1))[0,1]:+.4f}")
print(f"corr(wc_perp @ r_perp, fc2_wc @ u1) = {np.corrcoef(x_rp, fc2_wc @ u1)[0,1]:+.4f}")

# Check if r_perp aligns with U1[:, 2] or any top SV of fc1_w!
print("r_perp_u projections on top 10 left-SVs of fc1_w:", np.round(r_perp_u @ U1[:, :10], 3))
print("Energy of r_perp_u in top 8 SVs of fc1_w:", round(float(np.sum((r_perp_u @ U1[:, :8])**2)), 4))

# 2. Check how much [th] vs [delta] vs [blend] differ under BOTH H2 (u_real != u1) AND H3 (pure noise)!
# Under H2: suppose true h_bar = L * u_real where u_real = norm(u1 - kappa * r_perp_u) (or any eps_perp causing resid_cs!)
# Under H3: suppose true h_bar = L * u1 and resid_cs is pure noise in fc2_w.
# Let's check using exact 9D MVN accuracy at CS, b=0.35 and CS, b=0.5!
alpha_cs = -c_fit[0]
Sig0_cs = 2.0 * alpha_cs * L * (P_perp @ M_cs @ P_perp)

# Build Probit(CS, b=0.35) and LDA(CS, b=0.5)
from scipy.optimize import minimize
from scipy.special import logsumexp, ndtr
_, _, Vtq = np.linalg.svd(wc_perp, full_matrices=False)
Q = Vtq[:19].T

def solve_probit(Sig0, beta=0.4):
    Sig_q = 0.5 * (Q.T @ Sig0 @ Q + (Q.T @ Sig0 @ Q).T)
    wc_q = wc_perp @ Q
    mu_q = wc_q @ Sig_q
    Sig_noise = beta * Sig_q
    target_norm2 = np.sum((S_perp @ Q)**2)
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
    # Init from LDA
    gamma = 0.1 / beta
    K = np.eye(10) / gamma + D_perp @ Sig0 @ D_perp.T
    W0 = S_perp - (S_perp @ Sig0 @ D_perp.T) @ np.linalg.inv(K) @ D_perp
    B0 = -0.5 * np.einsum('ij,jk,ik->i', S_perp, Sig0, W0)
    B0 -= B0.mean()
    res = minimize(obj_grad, np.concatenate([(W0@Q).ravel(), B0]), jac=True, method='L-BFGS-B', options={'ftol': 1e-13, 'gtol': 1e-8, 'maxiter': 1500})
    A_opt = res.x[:190].reshape(10, 19); A_opt -= A_opt.mean(0, keepdims=True)
    B_opt = res.x[190:200]; B_opt -= B_opt.mean()
    W_opt = A_opt @ Q.T
    sc = np.linalg.norm(S_perp) / np.linalg.norm(W_opt)
    return W_opt * sc, B_opt * sc

W_pr, B_pr = solve_probit(Sig0_cs, beta=0.4)
avg_resid_pair = np.array([0.5*(resid_cs[a] + resid_cs[b]) for a, b in pairs])  # in u1 units!
avg_resid_pair -= avg_resid_pair.mean()

# Evaluate rho in [0.0 (pure th), 0.25, 0.5, 0.75, 1.0 (full delta)] under:
#   - World H3 (zero real residual: true bias shift = 0)
#   - World H1/H2 (real residual = L * avg_resid_pair: true class means shifted so optimal bias adds L * avg_resid_pair!)
#   Wait: check H2 specifically! If h_bar = L * (u1 + eps_perp) where wc_perp @ eps_perp = -resid_cs,
#   then ANY linear layer W_p + c_m u1 gets extra mean logit L * (W_p @ eps_perp) + L * c_m!
#   Solve minimum-norm eps_perp in span(wc_perp) such that wc_perp @ eps_perp = -resid_cs!
eps_perp = np.linalg.lstsq(wc_perp, -resid_cs, rcond=None)[0]
print(f"\n||eps_perp|| to explain 100% of resid_cs via H2: {np.linalg.norm(eps_perp):.4f} (angle from u1 = {np.degrees(np.arctan(np.linalg.norm(eps_perp))):.1f} deg)")
shift_H2 = L * (W_pr @ eps_perp)  # spurious shift that [th] suffers under H2!
shift_H2 -= shift_H2.mean()
print("Spurious logit shift under H2 if using [th]:", np.round(shift_H2, 3))
print("L * avg_resid_pair (delta correction):      ", np.round(L * avg_resid_pair, 3))
print("Sum (residual error of [delta] under H2):   ", np.round(shift_H2 + L * avg_resid_pair, 3))

def eval_acc_with_bias_err(W_p, B_eff, Sig0_w, beta_w):
    mu = wc_perp @ Sig0_w
    Sigma_w = beta_w * Sig0_w
    M_log = mu @ W_p.T + B_eff[None, :]
    G = W_p @ Sigma_w @ W_p.T
    accs = []
    for j in range(20):
        c = breed_to_class[j]
        others = [k for k in range(10) if k != c]
        mean_Y = M_log[j, others] - M_log[j, c]
        Cov_Y = G[np.ix_(others, others)] - G[others, c][:, None] - G[c, others][None, :] + G[c, c]
        Cov_Y = 0.5 * (Cov_Y + Cov_Y.T)
        sd = np.sqrt(np.maximum(np.diag(Cov_Y), 1e-12))
        z_upper = -mean_Y / sd
        Corr_Y = Cov_Y / np.outer(sd, sd) + 1e-8 * np.eye(9)
        p = multivariate_normal.cdf(z_upper, mean=np.zeros(9), cov=Corr_Y, maxpts=15000, abseps=4e-3, rng=np.random.default_rng(0))
        accs.append(float(p))
    return 100.0 * np.mean(accs)

print("\n--- [th] (rho=0) vs [blend] vs [delta] (rho=1) under H3 (resid=noise) vs H2 (resid=shifted h_bar) at CS, b=0.4 ---")
for rho in [0.0, 0.25, 0.5, 0.75, 1.0]:
    B_cand = B_pr + rho * (L * avg_resid_pair)
    acc_H3 = eval_acc_with_bias_err(W_pr, B_cand, Sig0_cs, 0.4)
    acc_H2 = eval_acc_with_bias_err(W_pr, B_cand + shift_H2, Sig0_cs, 0.4)
    # Also check H2 with 50% real / 50% noise:
    acc_mix = eval_acc_with_bias_err(W_pr, B_cand + 0.5 * shift_H2, Sig0_cs, 0.4)
    print(f"  rho={rho:.2f}: H3 (noise)={acc_H3:6.2f}% | H2 (shifted h_bar)={acc_H2:6.2f}% | 50/50={acc_mix:6.2f}% | worst={min(acc_H3, acc_H2):6.2f}%")
