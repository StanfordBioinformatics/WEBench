# WHY: Check exact mixing-matrix residual cancellation (A @ resid_tot), check stability of Probit across beta and metric choices, and verify predicted-class marginal balance via exact 9D MVN probabilities.
import numpy as np
from scipy.optimize import minimize
from scipy.special import ndtr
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

U1, S1, Vt1 = np.linalg.svd(fc1_w, full_matrices=True)
_, _, Vtq = np.linalg.svd(wc_perp, full_matrices=False)
Q = Vtq[:19].T

def cho_saul_cov(Sigma_z):
    s = np.sqrt(np.maximum(np.diag(Sigma_z), 1e-12))
    rho = np.clip(Sigma_z / np.outer(s, s), -1.0, 1.0)
    theta = np.arccos(rho)
    cov = np.outer(s, s) / (2.0 * np.pi) * (np.sqrt(np.maximum(0.0, 1.0 - rho**2)) + rho * (np.pi - theta) - 1.0)
    return 0.5 * (cov + cov.T)

M_cs = cho_saul_cov(fc1_w @ fc1_w.T)
M_half = U1 @ np.diag(S1) @ U1.T
L = 7.0

def get_sig0_and_resid(M):
    q = np.einsum('ij,jk,ik->i', wc_perp, M, wc_perp)
    y = fc2_wc @ u1 + fc2_bc / L
    A = np.column_stack([q, np.ones(20)])
    c, _, _, _ = np.linalg.lstsq(A, y, rcond=None)
    alpha = -c[0]
    resid = y - A @ c
    Sig0 = 2.0 * alpha * L * (P_perp @ M @ P_perp)
    return Sig0, alpha, resid

Sig0_cs, alpha_cs, resid_cs = get_sig0_and_resid(M_cs)
Sig0_half, alpha_half, resid_half = get_sig0_and_resid(M_half)

def solve_probit(Sig0, beta=0.4):
    Sig_q = 0.5 * (Q.T @ Sig0 @ Q + (Q.T @ Sig0 @ Q).T)
    wc_q = wc_perp @ Q
    mu_q = wc_q @ Sig_q
    Sig_noise = beta * Sig_q
    gamma = 0.1 / beta
    K = np.eye(10) / gamma + D_perp @ Sig0 @ D_perp.T
    W_lda_p = S_perp - (S_perp @ Sig0 @ D_perp.T) @ np.linalg.inv(K) @ D_perp
    B_lda = -0.5 * np.einsum('ij,jk,ik->i', S_perp, Sig0, W_lda_p); B_lda -= B_lda.mean()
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
    res = minimize(obj_grad, np.concatenate([(W_lda_p@Q).ravel(), B_lda]), jac=True, method='L-BFGS-B', options={'ftol': 1e-14, 'gtol': 1e-9, 'maxiter': 2000})
    A_opt = res.x[:190].reshape(10, 19); A_opt -= A_opt.mean(0, keepdims=True)
    B_opt = res.x[190:200]; B_opt -= B_opt.mean()
    W_opt = A_opt @ Q.T
    sc = np.sum(W_opt * W_lda_p) / np.sum(W_opt**2)
    return W_opt * sc, B_opt * sc

# 1. Exact mixing-matrix residual A_mix @ resid_cs vs sc_rel * avg_resid!
W_pr, B_pr = solve_probit(Sig0_cs, 0.4)
# Express W_pr = A_mix @ wc_perp using minimum-norm pseudoinverse (sum_j A_mix[m,j] = 0 automatically since wc_perp sums to 0!)
A_mix = W_pr @ np.linalg.pinv(wc_perp)  # (10, 20)
print(f"Reconstruction ||A_mix @ wc_perp - W_pr|| = {np.linalg.norm(A_mix @ wc_perp - W_pr):.2e}")
exact_resid = A_mix @ resid_cs
exact_resid -= exact_resid.mean()
sc_rel = np.sum(W_pr * S_perp) / np.sum(S_perp**2)
avg_resid = np.array([0.5 * (resid_cs[a] + resid_cs[b]) for a, b in pairs])
avg_resid -= avg_resid.mean()
print("sc_rel * avg_resid:", np.round(sc_rel * avg_resid, 4))
print("exact A_mix@resid :", np.round(exact_resid, 4))
print("max diff (in u1)  :", round(float(np.max(np.abs(exact_resid - sc_rel * avg_resid))), 4),
      f"(= {7.0*np.max(np.abs(exact_resid - sc_rel * avg_resid)):.3f} logits)")

# Verify exact_resid under H2 (eps_perp = pinv(wc_perp) @ (-resid_cs)):
eps_perp = np.linalg.pinv(wc_perp) @ (-resid_cs)
shift_H2 = W_pr @ eps_perp  # in u1 units!
print("H2 shift + exact_resid (should be ~0!):", np.round(shift_H2 + exact_resid, 6))

# Print A_mix structure (what weights Probit puts on each class's own pair (a, b) and top other breeds!)
print("\n--- Mixing matrix A_mix (W_pr[m] = sum_j A_mix[m, j] * wc_perp[j]) ---")
for m, (a, b) in enumerate(pairs):
    others = [(j, float(A_mix[m, j])) for j in range(20) if j not in (a, b)]
    others.sort(key=lambda x: -abs(x[1]))
    top3 = [(j, round(v, 3)) for j, v in others[:3]]
    print(f"  C{m} ({a:2d},{b:2d}): own=({A_mix[m,a]:+.3f}, {A_mix[m,b]:+.3f}) | top other breeds: {top3}")

# 2. Check stability of Probit(CS, beta) across beta = 0.25, 0.35, 0.40, 0.50, 0.70!
print("\n--- Stability of Probit(CS, beta) relative to beta=0.40 ---")
for b in [0.25, 0.35, 0.40, 0.50, 0.70]:
    Wb, Bb = solve_probit(Sig0_cs, b)
    cw = np.sum(Wb * W_pr) / (np.linalg.norm(Wb) * np.linalg.norm(W_pr))
    cb = np.sum(Bb * B_pr) / (np.linalg.norm(Bb) * np.linalg.norm(B_pr))
    print(f"  beta={b:.2f} vs 0.40: cos(W)={cw:.5f}, cos(B)={cb:.5f}")

# 3. Exact 9D MVN predicted-class marginal probabilities (10 classes) for Naive vs Probit(CS, 0.4) at CS, b=0.4!
# Note: P(pred = k | breed j) = P(L_k > L_l for all l != k | j)
def class_marginals(W_p, B, Sig0_w, beta_w):
    mu = wc_perp @ Sig0_w
    Sigma_w = beta_w * Sig0_w
    M_log = mu @ W_p.T + B[None, :]
    G = W_p @ Sigma_w @ W_p.T
    conf = np.zeros((10, 10))  # conf[true_c, pred_k]
    for j in range(20):
        tc = breed_to_class[j]
        for k in range(10):
            others = [l for l in range(10) if l != k]
            mean_Y = M_log[j, others] - M_log[j, k]
            Cov_Y = G[np.ix_(others, others)] - G[others, k][:, None] - G[k, others][None, :] + G[k, k]
            Cov_Y = 0.5 * (Cov_Y + Cov_Y.T)
            sd = np.sqrt(np.maximum(np.diag(Cov_Y), 1e-12))
            z_upper = -mean_Y / sd
            Corr_Y = Cov_Y / np.outer(sd, sd) + 1e-8 * np.eye(9)
            p = multivariate_normal.cdf(z_upper, mean=np.zeros(9), cov=Corr_Y, maxpts=8000, abseps=6e-3, rng=np.random.default_rng(0))
            conf[tc, k] += 0.5 * float(p)
    return conf

b_enc_avg = np.array([0.5 * (L*(fc2_wc[a]@u1 + fc2_wc[b]@u1) + fc2_bc[a] + fc2_bc[b]) for a, b in pairs])
b_enc_avg -= b_enc_avg.mean()
conf_naive = class_marginals(S_perp, b_enc_avg, Sig0_cs, 0.4)
conf_pr    = class_marginals(W_pr, B_pr, Sig0_cs, 0.4)
print("\n--- Predicted class marginal distribution (%) in CS, b=0.4 (ideal = 10.0% each!) ---")
print("  Class:   " + " ".join(f"  C{c}  " for c in range(10)) + " | Acc")
print("  Naive :  " + " ".join(f"{100*v:5.1f}%" for v in conf_naive.mean(axis=0)) + f" | {100*np.mean(np.diag(conf_naive)):5.2f}%")
print("  Probit:  " + " ".join(f"{100*v:5.1f}%" for v in conf_pr.mean(axis=0))    + f" | {100*np.mean(np.diag(conf_pr)):5.2f}%")
print("  Probit recall per class:", [round(100*float(conf_pr[c, c]), 1) for c in range(10)])

# Save refined candidate using exact A_mix @ resid_cs (rho = 0.75 and rho = 1.0)
for tag, rho in [("exact_r050", 0.50), ("exact_r075", 0.75), ("exact_r100", 1.00)]:
    W_full = W_pr + np.outer(B_pr / L + rho * exact_resid, u1)
    np.savez(f"/work/cand_probit_{tag}.npz", new_fc2_w=W_full.astype(np.float64), new_fc2_b=np.zeros(10, dtype=np.float64))
print("Saved /work/cand_probit_exact_r{050,075,100}.npz")
