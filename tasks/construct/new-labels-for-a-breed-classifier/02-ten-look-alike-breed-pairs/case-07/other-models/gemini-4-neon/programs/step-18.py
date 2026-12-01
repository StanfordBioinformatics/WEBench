# WHY: Analyze resid_u1 structure (H1/H2), compare closed-form weight-only Probit, MGF, and Pooled LDA designs across covariance worlds and beta regimes, and inspect how their 10x20 mixing weights and biases differ.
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

M_I = np.eye(128)
M_half = U1 @ np.diag(S1) @ U1.T
M_cs = cho_saul_cov(fc1_w @ fc1_w.T)
M_fc1 = fc1_w @ fc1_w.T

L = 7.0
def get_alpha_and_resid(M, include_b=False):
    q = np.einsum('ij,jk,ik->i', wc_perp, M, wc_perp)
    y = (fc2_wc @ u1) + (fc2_bc / L if include_b else 0.0)
    A = np.column_stack([q, np.ones(20)])
    coef, _, _, _ = np.linalg.lstsq(A, y, rcond=None)
    pred = A @ coef
    r2 = 1.0 - np.var(y - pred) / np.var(y)
    return -coef[0], y - pred, r2

print("--- Check R^2 of (fc2_wc @ u1) vs (fc2_wc @ u1 + fc2_bc / L) against -alpha * q ---")
for name, M in [("I", M_I), ("half", M_half), ("CS", M_cs), ("FC1", M_fc1)]:
    a0, r0, r2_0 = get_alpha_and_resid(M, False)
    a1, r1, r2_1 = get_alpha_and_resid(M, True)
    print(f"  {name:5s}: without b: alpha={a0:.4f}, R^2={r2_0:.4f} | with b/7: alpha={a1:.4f}, R^2={r2_1:.4f}")

# Check if resid_u1 correlates with wc_perp @ v for Pass 1+2 h_mean, fc1_b, -w_mean!
a_cs, resid_cs, _ = get_alpha_and_resid(M_cs, True)
d1 = np.load("/work/pass_1.npz")["source__fc1"][[5,6,7,8,9,10,12,14,15]]
d2 = np.load("/work/pass_2.npz")["source__fc1"]
h_comb = np.vstack([d1, d2])
h_comb_m = h_comb.mean(axis=0)
h_comb_p = P_perp @ h_comb_m
h_comb_p /= np.linalg.norm(h_comb_p)
for vname, v in [
    ("fc1_b_perp", P_perp @ fc1_b),
    ("fc1_row_norms_perp", P_perp @ np.linalg.norm(fc1_w, axis=1)),
    ("-w_mean_perp", P_perp @ (-fc2_w.mean(axis=0))),
    ("Pass1+2 h_mean_perp", h_comb_p),
]:
    v = v / np.linalg.norm(v)
    print(f"  corr(resid_cs, wc_perp @ {vname:20s}) = {np.corrcoef(resid_cs, wc_perp @ v)[0,1]:+.4f}")

# Check whether resid_cs lies in span of U1[:8] (signal) vs U1[8:]!
# Specifically, regress resid_cs on wc_perp @ U1[:, k] for k=0..7
print("  Top correlations of resid_cs with top 8 fc1 SVs (wc_perp @ U1[:, k]):")
cs_corrs = [round(float(np.corrcoef(resid_cs, wc_perp @ U1[:, k])[0,1]), 3) for k in range(8)]
print("   ", cs_corrs)

# 2. Build Sigma0 models (using include_b=True alpha)
Sigma0 = {
    "I":    2.0 * get_alpha_and_resid(M_I, True)[0]    * L * (P_perp @ M_I    @ P_perp),
    "half": 2.0 * get_alpha_and_resid(M_half, True)[0] * L * (P_perp @ M_half @ P_perp),
    "CS":   2.0 * get_alpha_and_resid(M_cs, True)[0]   * L * (P_perp @ M_cs   @ P_perp),
    "FC1":  2.0 * get_alpha_and_resid(M_fc1, True)[0]  * L * (P_perp @ M_fc1  @ P_perp),
}

# Orthonormal basis Q for span(wc_perp) (dim 19)
_, _, Vtq = np.linalg.svd(wc_perp, full_matrices=False)
Q = Vtq[:19].T

def solve_mgf(Sig0, beta=0.35, l2_reg=1e-6):
    Sig_q = 0.5 * (Q.T @ Sig0 @ Q + (Q.T @ Sig0 @ Q).T)
    wc_q = wc_perp @ Q
    mu_q = wc_q @ Sig_q
    Sig_noise = beta * Sig_q

    def obj_grad(params):
        A = params[:190].reshape(10, 19)
        B = params[190:200]
        M_mat = mu_q @ A.T + B[None, :]
        AS = A @ Sig_noise
        G = AS @ A.T
        dg = np.diag(G)
        V = dg[:, None] + dg[None, :] - 2.0 * G
        c_idx = breed_to_class
        E = M_mat - M_mat[np.arange(20), c_idx][:, None] + 0.5 * V[c_idx, :]
        lse = logsumexp(E, axis=1)
        loss = np.mean(lse) + 0.5 * l2_reg * np.sum(A**2)
        P = np.exp(E - lse[:, None]) / 20.0
        dM = P.copy()
        dM[np.arange(20), c_idx] -= 1.0 / 20.0
        gB = dM.sum(axis=0)
        gA = dM.T @ mu_q + l2_reg * A
        Wv = np.zeros((10, 10))
        np.add.at(Wv, c_idx, P)
        W_sym = Wv + Wv.T
        gA += (W_sym.sum(axis=1)[:, None] * A - W_sym @ A) @ Sig_noise
        return loss, np.concatenate([gA.ravel(), gB])

    A0 = (0.5 / beta) * (S_perp @ Q)
    B0 = -0.25 / beta * np.einsum('ij,jk,ik->i', S_perp, Sig0, S_perp)
    res = minimize(obj_grad, np.concatenate([A0.ravel(), B0]), jac=True, method='L-BFGS-B', options={'ftol': 1e-13, 'gtol': 1e-9, 'maxiter': 1000})
    A_opt = res.x[:190].reshape(10, 19)
    B_opt = res.x[190:200]
    A_opt -= A_opt.mean(axis=0, keepdims=True)
    B_opt -= B_opt.mean()
    # Normalize scale so mean row norm of W matches mean row norm of S_perp (clean, interpretable!)
    W_opt = A_opt @ Q.T
    sc = np.linalg.norm(S_perp) / np.linalg.norm(W_opt)
    return W_opt * sc, B_opt * sc

def solve_probit_ub(Sig0, beta=0.5, l2_reg=1e-5):
    """
    Minimize purely weight-derived closed-form pairwise Gaussian error union bound:
      J_probit(W, B) = (1/20) sum_{j=0}^{19} sum_{k != c(j)} Phi( -(M[j, c] - M[j, k]) / sqrt(V[c, k]) )
    with small norm anchor (||A||_F - ||S_q||_F)^2 to fix scale invariance cleanly.
    """
    Sig_q = 0.5 * (Q.T @ Sig0 @ Q + (Q.T @ Sig0 @ Q).T)
    wc_q = wc_perp @ Q
    mu_q = wc_q @ Sig_q
    Sig_noise = beta * Sig_q
    target_norm2 = np.sum((S_perp @ Q)**2)

    # Precompute pair mask (20, 10) where k != c(j)
    mask = np.ones((20, 10), dtype=bool)
    mask[np.arange(20), breed_to_class] = False

    def obj_grad(params):
        A = params[:190].reshape(10, 19)
        B = params[190:200]
        M_mat = mu_q @ A.T + B[None, :]  # (20, 10)
        AS = A @ Sig_noise
        G = AS @ A.T
        dg = np.diag(G)
        V = np.maximum(dg[:, None] + dg[None, :] - 2.0 * G, 1e-8)  # (10, 10)
        c_idx = breed_to_class
        # diff_M[j, k] = M[j, k] - M[j, c_j]
        diff_M = M_mat - M_mat[np.arange(20), c_idx][:, None]  # (20, 10)
        sd = np.sqrt(V[c_idx, :])  # (20, 10)
        z = diff_M / sd  # positive when k > c (error!)
        # Phi(z) where mask is True
        phi_val = np.where(mask, ndtr(z), 0.0)
        # Anchor scale smoothly
        a_n2 = np.sum(A**2)
        scale_pen = 0.01 * (a_n2 - target_norm2)**2
        loss = np.sum(phi_val) / 20.0 + scale_pen + 0.5 * l2_reg * a_n2

        # d Phi(z) / dz = exp(-0.5 z^2) / sqrt(2*pi)
        dphi = np.where(mask, np.exp(-0.5 * z**2) / np.sqrt(2.0 * np.pi), 0.0) / 20.0
        # dL / d(diff_M[j,k]) = dphi[j,k] / sd[j,k]
        d_diffM = dphi / sd
        dM = d_diffM.copy()
        dM[np.arange(20), c_idx] -= d_diffM.sum(axis=1)
        gB = dM.sum(axis=0)
        gA = dM.T @ mu_q + (0.04 * (a_n2 - target_norm2) + l2_reg) * A

        # dL / d(V[c, k]) = sum_{j: c_j=c} dphi[j,k] * (-0.5 * diff_M[j,k] / V[c,k]^{3/2})
        dV_j = dphi * (-0.5 * z / V[c_idx, :])  # (20, 10)
        Wv = np.zeros((10, 10))
        np.add.at(Wv, c_idx, dV_j)
        W_sym = 2.0 * (Wv + Wv.T)  # factor 2 since dV[c,k]/dA_k = 2*Sig*(A_k - A_c)
        gA += (W_sym.sum(axis=1)[:, None] * A - W_sym @ A) @ Sig_noise
        return loss, np.concatenate([gA.ravel(), gB])

    # Init from MGF(beta)
    W0, B0 = solve_mgf(Sig0, beta=max(beta, 0.3))
    A0 = W0 @ Q
    res = minimize(obj_grad, np.concatenate([A0.ravel(), B0]), jac=True, method='L-BFGS-B', options={'ftol': 1e-13, 'gtol': 1e-8, 'maxiter': 1500})
    A_opt = res.x[:190].reshape(10, 19)
    B_opt = res.x[190:200]
    A_opt -= A_opt.mean(axis=0, keepdims=True)
    B_opt -= B_opt.mean()
    W_opt = A_opt @ Q.T
    sc = np.linalg.norm(S_perp) / np.linalg.norm(W_opt)
    return W_opt * sc, B_opt * sc

def exact_10class_acc(W_p, B, Sig0_w, beta_w):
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
        p = multivariate_normal.cdf(z_upper, mean=np.zeros(9), cov=Corr_Y, maxpts=15000, abseps=4e-3, rng=np.random.default_rng(0))
        accs.append(float(p))
    return 100.0 * np.mean(accs)

def build_lda(Sig0_d, beta_d):
    gamma = 0.1 / beta_d
    K = np.eye(10) / gamma + D_perp @ Sig0_d @ D_perp.T
    W_p = S_perp - (S_perp @ Sig0_d @ D_perp.T) @ np.linalg.inv(K) @ D_perp
    B_th = -0.5 * np.einsum('ij,jk,ik->i', S_perp, Sig0_d, W_p)
    return W_p, B_th

# Compare LDA, MGF, Probit!
b_enc_20 = L * (fc2_wc @ u1) + fc2_bc
b_enc_avg = np.array([0.5 * (b_enc_20[a] + b_enc_20[b]) for a, b in pairs])

cands = [
    ("Naive avg",          S_perp, b_enc_avg),
    ("LDA(CS, b=0.5)",     *build_lda(Sigma0["CS"], 0.5)),
    ("MGF(half, b=0.25)",  *solve_mgf(Sigma0["half"], 0.25)),
    ("MGF(CS,   b=0.25)",  *solve_mgf(Sigma0["CS"],   0.25)),
    ("MGF(CS,   b=0.35)",  *solve_mgf(Sigma0["CS"],   0.35)),
    ("Probit(half, b=0.5)",*solve_probit_ub(Sigma0["half"], 0.5)),
    ("Probit(CS,   b=0.5)",*solve_probit_ub(Sigma0["CS"],   0.5)),
    ("Probit(CS,  b=0.35)",*solve_probit_ub(Sigma0["CS"],   0.35)),
    ("Probit(CS,  b=1.0)", *solve_probit_ub(Sigma0["CS"],   1.0)),
]

test_worlds = [
    ("I,b=1",    Sigma0["I"],   1.0),
    ("CS,b=1",   Sigma0["CS"],  1.0),
    ("CS,b=.5",  Sigma0["CS"],  0.5),
    ("FC1,b=.5", Sigma0["FC1"], 0.5),
    ("CS,b=.35", Sigma0["CS"],  0.35),
    ("CS,b=.20", Sigma0["CS"],  0.20),
]
print("\n--- EXACT 9D MVN ACCURACY (%): Naive vs LDA vs MGF vs Probit ---")
print(f"{'Design':22s} | " + " | ".join(f"{wn:8s}" for wn, _, _ in test_worlds) + " | AVG")
print("-" * 92)
cand_dict = {}
for dname, W_p, B in cands:
    cand_dict[dname] = (W_p, B)
    vals = [exact_10class_acc(W_p, B, S0, bw) for _, S0, bw in test_worlds]
    print(f"{dname:22s} | " + " | ".join(f"{v:7.2f}%" for v in vals) + f" | {np.mean(vals):6.2f}%")

# Inspect similarity between LDA, MGF, and Probit weight matrices & biases!
print("\n--- Pairwise cosine similarity of W_p and B between LDA, MGF, Probit ---")
keys = ["LDA(CS, b=0.5)", "MGF(CS,   b=0.35)", "Probit(CS,   b=0.5)", "Probit(CS,  b=0.35)"]
for i in range(len(keys)):
    for j in range(i+1, len(keys)):
        W1, B1 = cand_dict[keys[i]]
        W2, B2 = cand_dict[keys[j]]
        cw = np.sum(W1 * W2) / (np.linalg.norm(W1) * np.linalg.norm(W2))
        cb = np.sum(B1 * B2) / (np.linalg.norm(B1) * np.linalg.norm(B2))
        print(f"  {keys[i]:20s} vs {keys[j]:20s}: cos(W)={cw:.4f}, cos(B)={cb:.4f}")

# Print the 10 biases B/L (in u1 units!) for each design vs Naive S.u1!
print("\n--- Class biases B/L (in u1 units, zero-mean) ---")
s_u1 = np.array([0.5*(fc2_wc[a]@u1 + fc2_wc[b]@u1) for a, b in pairs])
print("  Class:        " + " ".join(f"   C{c}  " for c in range(10)))
print("  Naive S.u1:   " + " ".join(f"{v:+7.4f}" for v in s_u1))
for k in keys:
    W_k, B_k = cand_dict[k]
    b_u1 = B_k / L
    b_u1 = b_u1 - b_u1.mean()
    print(f"  {k[:13]:13s} " + " ".join(f"{v:+7.4f}" for v in b_u1))
