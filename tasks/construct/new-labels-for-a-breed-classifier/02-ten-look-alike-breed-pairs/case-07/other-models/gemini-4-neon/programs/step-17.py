# WHY: Optimize the closed-form weight-only convex Chernoff/MGF objective J_MGF(W, B) and compare its exact 9D MVN 10-class accuracy and cross-world robustness against Naive Averaging and Pooled LDA.
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, ndtr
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

# Base Sigma_0 = 2 * alpha * L * P_perp M P_perp (this is Sigma_true / beta, and mu_j = Sigma_0 @ wc_perp[j]!)
Sigma0 = {
    "I":    2.0 * get_alpha(M_I)    * L * (P_perp @ M_I    @ P_perp),
    "half": 2.0 * get_alpha(M_half) * L * (P_perp @ M_half @ P_perp),
    "CS":   2.0 * get_alpha(M_cs)   * L * (P_perp @ M_cs   @ P_perp),
    "FC1":  2.0 * get_alpha(M_fc1)  * L * (P_perp @ M_fc1  @ P_perp),
}

# Orthonormal basis Q (128 x 19) for span(wc_perp) — recall optimal W lies strictly in span(wc_perp)!
Uq, Sq, Vtq = np.linalg.svd(wc_perp, full_matrices=False)
Q = Vtq[:19].T  # (128, 19), orthonormal cols

def solve_mgf_weight_only(Sig0, beta=1.0, l2_reg=1e-6):
    """
    Minimize purely weight-derived convex Chernoff/MGF objective:
      J(W, B) = (1/20) sum_j log sum_k exp( (W_k - W_c)^T mu_j + (B_k - B_c) + 0.5 * (W_k - W_c)^T Sigma (W_k - W_c) )
    where mu_j = Sig0 @ wc_perp[j] and Sigma = beta * Sig0.
    Parameterized in the 19-dim basis Q of span(wc_perp): W = A @ Q^T, A in R^{10x19}, B in R^{10}.
    """
    # Reduce Sig0 and mu to 19-dim coordinates:
    # W_k = Q @ a_k => W_k^T mu_j = a_k^T (Q^T Sig0 wc_perp[j])
    # W_k^T Sigma W_l = a_k^T (beta * Q^T Sig0 Q) a_l
    Sig_q = Q.T @ Sig0 @ Q  # (19, 19)
    Sig_q = 0.5 * (Sig_q + Sig_q.T)
    wc_q = wc_perp @ Q  # (20, 19)
    mu_q = wc_q @ Sig_q  # (20, 19)
    Sig_noise = beta * Sig_q  # (19, 19)

    def obj_and_grad(params):
        A = params[:190].reshape(10, 19)
        B = params[190:200]
        # Center A and B for gauge invariance (zero sum over 10 classes)
        # Mean logits: M[j, k] = mu_q[j] . A[k] + B[k]
        M_mat = mu_q @ A.T + B[None, :]  # (20, 10)
        # Quadratic matrix G[k, l] = A[k]^T Sig_noise A[l]
        AS = A @ Sig_noise  # (10, 19)
        G = AS @ A.T  # (10, 10)
        dg = np.diag(G)
        V = dg[:, None] + dg[None, :] - 2.0 * G  # (10, 10), V[c, k] = (A_k - A_c)^T Sig_noise (A_k - A_c)

        # Exponent E[j, k] = (M[j, k] - M[j, c_j]) + 0.5 * V[c_j, k]
        c_idx = breed_to_class  # (20,)
        E = M_mat - M_mat[np.arange(20), c_idx][:, None] + 0.5 * V[c_idx, :]  # (20, 10)
        lse = logsumexp(E, axis=1)  # (20,)
        loss = np.mean(lse) + 0.5 * l2_reg * np.sum(A**2)

        # Softmax weights P[j, k] = exp(E[j, k] - lse[j])
        P = np.exp(E - lse[:, None]) / 20.0  # (20, 10)

        # Gradient wrt M_mat: +P[j, k] for k, and -sum_k P[j, k] = -1/20 for k=c_j
        dM = P.copy()
        dM[np.arange(20), c_idx] -= 1.0 / 20.0  # (20, 10)
        gB = dM.sum(axis=0)  # (10,)
        gA = dM.T @ mu_q + l2_reg * A  # (10, 19)

        # Gradient wrt V[c, k]: sum_{j: c_j = c} 0.5 * P[j, k]
        # Let Wv[c, k] = sum_{j: c_j = c} P[j, k] (10, 10)
        Wv = np.zeros((10, 10))
        np.add.at(Wv, c_idx, P)
        # Note d(0.5 * V[c, k])/dA_k = Sig_noise (A_k - A_c), d/dA_c = -Sig_noise (A_k - A_c)
        # Wait: let sym W_sym = 0.5*(Wv + Wv.T); check:
        # sum_{c, k} 0.5 * Wv[c, k] * (A_k - A_c)^T Sig_noise (A_k - A_c)
        # = sum_{c, k} 0.5 * W_sym[c, k] * (A_k - A_c)^T Sig_noise (A_k - A_c)
        # Gradient wrt A_k: sum_c (Wv[c, k] + Wv[k, c]) * Sig_noise (A_k - A_c)
        W_sym = Wv + Wv.T  # (10, 10)
        row_sum = W_sym.sum(axis=1)  # (10,)
        # sum_c W_sym[k, c] (A_k - A_c) = row_sum[k]*A_k - (W_sym @ A)[k]
        gA += (row_sum[:, None] * A - W_sym @ A) @ Sig_noise

        return loss, np.concatenate([gA.ravel(), gB])

    # Init from Pooled LDA scaled by 0.5/beta
    A0 = (0.5 / beta) * (S_perp @ Q)
    B0 = -0.25 / beta * np.einsum('ij,jk,ik->i', S_perp, Sig0, S_perp)
    x0 = np.concatenate([A0.ravel(), B0])
    res = minimize(obj_and_grad, x0, jac=True, method='L-BFGS-B', options={'ftol': 1e-13, 'gtol': 1e-9, 'maxiter': 1000})
    A_opt = res.x[:190].reshape(10, 19)
    B_opt = res.x[190:200]
    A_opt -= A_opt.mean(axis=0, keepdims=True)
    B_opt -= B_opt.mean()
    # Scale by 2*beta so W_opt has comparable scale to S_perp (doesn't affect argmax!)
    W_opt = (2.0 * beta) * (A_opt @ Q.T)
    B_opt = (2.0 * beta) * B_opt
    return W_opt, B_opt, res.fun, res.success

def exact_10class_acc(W_p, B, Sig0_w, beta_w):
    # mu_j = Sig0_w @ wc_perp[j], Sigma_w = beta_w * Sig0_w
    mu = wc_perp @ Sig0_w
    Sigma_w = beta_w * Sig0_w
    M_log = mu @ W_p.T + B[None, :]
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
        p = multivariate_normal.cdf(z_upper, mean=np.zeros(9), cov=Corr_Y, maxpts=25000, abseps=3e-3, rng=np.random.default_rng(0))
        accs.append(float(p))
    return 100.0 * np.mean(accs), accs

def build_lda(Sig0_d, beta_d):
    gamma = 0.1 / beta_d
    K = np.eye(10) / gamma + D_perp @ Sig0_d @ D_perp.T
    W_p = S_perp - (S_perp @ Sig0_d @ D_perp.T) @ np.linalg.inv(K) @ D_perp
    B_th = -0.5 * np.einsum('ij,jk,ik->i', S_perp, Sig0_d, W_p)
    return W_p, B_th

# Solve MGF for several (metric, beta) pairs
b_enc_20 = L * (fc2_wc @ u1) + fc2_bc
b_enc_avg = np.array([0.5 * (b_enc_20[a] + b_enc_20[b]) for a, b in pairs])

cands = [
    ("Naive avg (actual bias)", S_perp, b_enc_avg),
    ("Bias-corr avg (CS)", S_perp, -0.5 * np.einsum('ij,jk,ik->i', S_perp, Sigma0["CS"], S_perp)),
]
for m in ["half", "CS"]:
    for b in [0.5, 1.0]:
        W_l, B_l = build_lda(Sigma0[m], b)
        cands.append((f"LDA({m:4s}, beta={b:.1f})", W_l, B_l))
for m in ["I", "half", "CS", "FC1"]:
    for b in [0.35, 0.5, 1.0]:
        if m in ["half", "CS"] or b == 0.5:
            W_m, B_m, fval, ok = solve_mgf_weight_only(Sigma0[m], beta=b)
            cands.append((f"MGF({m:4s}, beta={b:.2f})", W_m, B_m))

# Evaluate across 6 test worlds: (I, half, CS, FC1) at beta=1.0 AND (CS, half) at beta=0.5!
test_worlds = [
    ("I,b=1",    Sigma0["I"],    1.0),
    ("CS,b=1",   Sigma0["CS"],   1.0),
    ("FC1,b=1",  Sigma0["FC1"],  1.0),
    ("I,b=.5",   Sigma0["I"],    0.5),
    ("CS,b=.5",  Sigma0["CS"],   0.5),
    ("FC1,b=.5", Sigma0["FC1"],  0.5),
    ("CS,b=.35", Sigma0["CS"],   0.35),
]
print(f"{'Design':24s} | " + " | ".join(f"{wn:8s}" for wn, _, _ in test_worlds) + " | AVG")
print("-" * 105)
for dname, W_p, B in cands:
    vals = [exact_10class_acc(W_p, B, S0, bw)[0] for _, S0, bw in test_worlds]
    print(f"{dname:24s} | " + " | ".join(f"{v:7.2f}%" for v in vals) + f" | {np.mean(vals):6.2f}%")
