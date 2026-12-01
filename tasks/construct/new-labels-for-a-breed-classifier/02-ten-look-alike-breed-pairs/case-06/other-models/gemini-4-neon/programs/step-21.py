# WHY: Compute exact closed-form Gaussian-ReLU covariance from (W1, b1) and stress-test LDA vs ExactUB across 12 ground-truth regimes and Pass 1+2 diagnostics.
import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm, multivariate_normal
from scipy.special import logsumexp

breeds = [
    "0:Abyss", "1:Bengl", "2:Birmn", "3:Bomby", "4:BritS",
    "5:MainC", "6:Persn", "7:Ragdl", "8:AmBld", "9:AmPit",
    "10:Bass", "11:Beag", "12:Cock", "13:Sett", "14:Kees",
    "15:Leon", "16:MinP", "17:Newf", "18:Pug",  "19:Samo"
]
pairs = [
    (10, 11), (5, 6), (14, 19), (15, 17), (3, 4),
    (0, 1), (16, 18), (8, 9), (12, 13), (2, 7)
]
breed_to_cls = {b: cid for cid, p in enumerate(pairs) for b in p}
cls_idx = np.array([breed_to_cls[u] for u in range(20)])

W2 = W["fc2_w"].astype(np.float64)
b2 = W["fc2_b"].astype(np.float64)
W1 = W["fc1_w"].astype(np.float64)
b1 = W["fc1_b"].astype(np.float64)
W2_c = W2 - W2.mean(axis=0, keepdims=True)
b2_c = b2 - b2.mean()

A = np.zeros((10, 20)); B = np.zeros((10, 20))
for cid, (u, v) in enumerate(pairs):
    A[cid, u] = 0.5; A[cid, v] = 0.5
    B[cid, u] = 1.0; B[cid, v] = -1.0

ones20 = np.ones((20, 1)) / np.sqrt(20.0)
Q19 = np.linalg.svd(np.eye(20) - ones20 @ ones20.T)[0][:, :19]

# 1. Exact closed-form Cho-Saul / bivariate Gaussian-ReLU covariance of h = ReLU(W1 g + b1)
#    (a) Zero-mean Cho-Saul exact arc-cosine kernel covariance:
#        Cov(ReLU(X), ReLU(Y)) = (s_i s_j / (2 pi)) * (sqrt(1-rho^2) - 1 + rho*(pi - arccos(rho)))
S_W1 = W1 @ W1.T
s_row = np.sqrt(np.diag(S_W1))
Rho = np.clip(S_W1 / np.outer(s_row, s_row), -1.0, 1.0)
S_ChoSaul = (np.outer(s_row, s_row) / (2.0 * np.pi)) * (np.sqrt(np.maximum(1.0 - Rho**2, 0.0)) - 1.0 + Rho * (np.pi - np.arccos(Rho)))

#    (b) With fc1_b threshold (sig_g = 0.8): exact diagonal + 1st & 2nd Hermite off-diagonal
sig_g = 0.8
s_a = sig_g * s_row
t0 = b1 / (s_a + 1e-12)
p0 = norm.cdf(t0)
phi0 = norm.pdf(t0)
h_mu0 = b1 * p0 + s_a * phi0
h_var0 = (b1**2 + s_a**2) * p0 + b1 * s_a * phi0 - h_mu0**2
Cov_a = (sig_g**2) * S_W1
S_ReLU_b = np.outer(p0, p0) * Cov_a + 0.5 * np.outer(phi0 / s_a, phi0 / s_a) * (Cov_a**2)
np.fill_diagonal(S_ReLU_b, h_var0)

# Compare S_ChoSaul and S_ReLU_b against 20-class LDA bias identity and Pass 1+2 empirical covariance
d1 = np.load("/work/pass_1.npz"); d2 = np.load("/work/pass_2.npz")
H_all = np.vstack([d1["source__fc1"][4:], d2["source__fc1"]]).astype(np.float64)
Z_all = np.vstack([d1["source__outputs"][4:], d2["source__outputs"]]).astype(np.float64)
Z2 = d2["source__outputs"].astype(np.float64)
Cov_hall = np.cov(H_all.T, ddof=1)
U2, _, Vt2 = np.linalg.svd(W2_c, full_matrices=False)
Q = Vt2[:19]
def mat_cos(X, Y): return np.sum(X*Y) / (np.linalg.norm(X)*np.linalg.norm(Y) + 1e-12)

z0 = W2_c @ h_mu0 + b2_c
print("1. Covariance model comparison (pure weights):")
for name, S in [("I", np.eye(128)), ("W1 W1^T", S_W1), ("P W1 W1^T P", np.outer(p0,p0)*S_W1),
                ("ChoSaul (exact ReLU)", S_ChoSaul), ("ReLU_b (with fc1_b)", S_ReLU_b)]:
    q = np.einsum("ui,ij,uj->u", W2_c, S, W2_c)
    r_z0 = np.corrcoef(-0.5*q, z0)[0, 1]
    c_emp = mat_cos(Q @ S @ Q.T, Q @ Cov_hall @ Q.T)
    print(f"  {name:22s}: r(z0, -0.5q)={r_z0:+.4f}, cos_W2(S, Cov_emp28)={c_emp:.4f}")

def norm_G(S):
    G = W2_c @ S @ W2_c.T
    return G / np.mean(np.diag(G))

def deconvolve_G(G_T_scaled):
    evals, evecs = np.linalg.eigh(0.5 * (G_T_scaled + G_T_scaled.T))
    evals = np.maximum(evals, 0.0)
    lam_W = 10.0 * (np.sqrt(1.0 + evals / 5.0) - 1.0)
    return (evecs * lam_W) @ evecs.T

G_CS = norm_G(S_ChoSaul)
G_RB = norm_G(S_ReLU_b)
G_P  = norm_G(np.outer(p0, p0) * S_W1)
G_I  = norm_G(np.eye(128))
G_E  = norm_G(Cov_hall + 0.05 * (np.trace(Cov_hall)/128.0) * np.eye(128))
# Deconvolved ReLU covariance at empirical Pass 2 total logit variance = 11.4!
G_RB_dec = deconvolve_G(G_RB * 11.4)
G_RB_dec_n = G_RB_dec / np.mean(np.diag(G_RB_dec))
print(f"  Deconv(ReLU_b * 11.4) : mean(diag(G_W))={np.mean(np.diag(G_RB_dec)):.2f}, r(z0,-0.5q)={np.corrcoef(-0.5*np.diag(G_RB_dec), z0)[0,1]:+.4f}")

def lda_C_gamma(G_des, alpha=0.025):
    MG = A @ G_des @ B.T; DG = B @ G_des @ B.T
    K = alpha * MG @ np.linalg.inv(np.eye(10) + alpha * DG)
    C_mat = A - K @ B
    C_mat = C_mat - C_mat.mean(axis=0, keepdims=True)
    gamma = 0.125 * np.diag(DG) + 0.5 * np.sum(K * MG, axis=1) - K @ np.diag(MG)
    gamma -= gamma.mean()
    return C_mat, gamma

def solve_exact_ub(G_des, init_C, init_gam):
    Ez = G_des - 0.5 * np.diag(G_des)[:, None]
    Ez_q = Q19.T @ Ez
    G_q = Q19.T @ G_des @ Q19
    Th0 = init_C @ Q19
    target_norm2 = np.sum(Th0**2)
    def loss_and_grad(x):
        Th = x[:190].reshape(10, 19); gam = x[190:].reshape(10)
        Es = Th @ Ez_q + gam[:, None]
        TG = Th @ G_q; Om = TG @ Th.T; dOm = np.diag(Om)
        Vmat = np.maximum(dOm[:, None] + dOm[None, :] - 2.0 * Om, 1e-10)
        Smat = np.sqrt(Vmat)
        M_ku = Es[cls_idx, np.arange(20)][None, :] - Es
        S_ku = Smat[:, cls_idx]
        Z_ku = M_ku / S_ku
        mask = np.ones((10, 20), dtype=bool); mask[cls_idx, np.arange(20)] = False
        loss = np.sum(np.where(mask, norm.sf(Z_ku), 0.0)) / 20.0
        mean_Th = Th.mean(axis=0, keepdims=True)
        norm_err = np.sum(Th**2) - target_norm2
        loss += 1e-4 * np.sum(mean_Th**2) + 1e-4 * (gam.mean()**2) + 1e-4 * (norm_err**2)
        dZ = np.where(mask, -norm.pdf(Z_ku) / 20.0, 0.0)
        dM = dZ / S_ku
        dV_ku = (-dZ * M_ku / (S_ku**2)) / (2.0 * S_ku)
        dEs = -dM
        for u in range(20): dEs[cls_idx[u], u] += dM[:, u].sum()
        dgam = dEs.sum(axis=1) + 2e-4 * gam.mean() / 10.0
        dTh = dEs @ Ez_q.T
        M_kc = np.zeros((10, 10))
        for u in range(20): M_kc[:, cls_idx[u]] += dV_ku[:, u]
        S_om = np.diag(M_kc.sum(axis=1) + M_kc.sum(axis=0)) - (M_kc + M_kc.T)
        dTh += 2.0 * S_om @ TG + 2e-4 * mean_Th / 10.0 + 4e-4 * norm_err * Th
        return float(loss), np.concatenate([dTh.ravel(), dgam.ravel()])
    res = minimize(loss_and_grad, np.concatenate([Th0.ravel(), init_gam.ravel()]), jac=True,
                   method="L-BFGS-B", options={"gtol": 1e-9, "ftol": 1e-13, "maxiter": 1000})
    Th_opt = res.x[:190].reshape(10, 19); Th_opt -= Th_opt.mean(axis=0, keepdims=True)
    gam_opt = res.x[190:].reshape(10); gam_opt -= gam_opt.mean()
    return Th_opt @ Q19.T, gam_opt

def exact_acc(G_true, C_mat, gamma, tau_true=1.0, het_scales=None, seed=0):
    G_tilde = G_true / tau_true
    Ez = G_tilde - 0.5 * np.diag(G_tilde)[:, None]
    Es = C_mat @ Ez + gamma[:, None]
    Cs_base = C_mat @ G_true @ C_mat.T
    accs = []
    for u in range(20):
        c = breed_to_cls[u]
        others = [k for k in range(10) if k != c]
        mu_m = np.array([Es[c, u] - Es[k, u] for k in others])
        T = np.zeros((9, 10))
        for j, k in enumerate(others):
            T[j, c] = 1.0; T[j, k] = -1.0
        sc = 1.0 if het_scales is None else het_scales[u]
        Sig_m = sc * (T @ Cs_base @ T.T)
        sd = np.sqrt(np.maximum(np.diag(Sig_m), 1e-12))
        upper = mu_m / sd
        Corr = Sig_m / np.outer(sd, sd)
        Corr = 0.5 * (Corr + Corr.T)
        w_e, v_e = np.linalg.eigh(Corr); w_e = np.maximum(w_e, 1e-6)
        Corr = (v_e * w_e) @ v_e.T; Corr /= np.sqrt(np.outer(np.diag(Corr), np.diag(Corr)))
        p = multivariate_normal.cdf(upper, mean=np.zeros(9), cov=Corr, maxpts=12000, abseps=4e-4, releps=4e-4, rng=seed + u)
        accs.append(float(p))
    return float(np.mean(accs))

# Heteroscedastic per-breed noise scales (0.6x to 1.5x variance across breeds)
rng_h = np.random.default_rng(7)
het_sc = rng_h.uniform(0.6, 1.5, size=20)
het_sc /= het_sc.mean()

# Build candidates (pure weights only!)
C_nai, g_nai = A - A.mean(0, keepdims=True), np.zeros(10)
cands = [("Naive", C_nai, g_nai)]
for label, Gm in [("ReLU_b", G_RB), ("ChoSaul", G_CS), ("DeconvRB", G_RB_dec_n)]:
    for q in [6.0, 7.0]:
        C_l, g_l = lda_C_gamma(Gm * q, 0.025)
        cands.append((f"LDA({label},q={q:g})", C_l, g_l))
        if label in ["ReLU_b", "DeconvRB"]:
            C_u, g_u = solve_exact_ub(Gm * q, C_l, g_l)
            cands.append((f"ExUB({label},q={q:g})", C_u, g_u))

regimes = [
    ("RB(4,1)",     G_RB * 4.0,       1.0, None),
    ("RB(6,1)",     G_RB * 6.0,       1.0, None),
    ("RB(8,1)",     G_RB * 8.0,       1.0, None),
    ("RB(12,1)",    G_RB * 12.0,      1.0, None),
    ("RB(16,1)",    G_RB * 16.0,      1.0, None),
    ("RB(8,2.0)",   G_RB * 16.0,      2.0, None),
    ("RB(8,0.6)",   G_RB * 4.8,       0.6, None),
    ("RB_het(8)",   G_RB * 8.0,       1.0, het_sc),
    ("PW1W(8,1)",   G_P * 8.0,        1.0, None),
    ("Dec(8,1)",    G_RB_dec_n * 8.0, 1.0, None),
    ("I(8,1)",      G_I * 8.0,        1.0, None),
    ("Emp28(8,1)",  G_E * 8.0,        1.0, None),
]

LSE_p2  = np.array([[logsumexp([z[u], z[v]]) for u, v in pairs] for z in Z2])
LSE_all = np.array([[logsumexp([z[u], z[v]]) for u, v in pairs] for z in Z_all])
def kl_lse(LSE, S):
    p = np.exp(LSE - logsumexp(LSE, axis=1, keepdims=True))
    logp = LSE - logsumexp(LSE, axis=1, keepdims=True)
    logq = S - logsumexp(S, axis=1, keepdims=True)
    return float(np.mean(np.sum(p * (logp - logq), axis=1)))

print("\n2. 12-regime MVN-CDF accuracy (%) + Pass 2 / Pass 1+2 KL(lse||s):")
hdr = f"{'Candidate':20s} | " + " ".join([f"{r[0]:>9s}" for r in regimes[:6]]) + " | " + " ".join([f"{r[0]:>9s}" for r in regimes[6:]]) + " | MEAN  | vsNai | P2KL  AllKL"
print(hdr)
print("-" * len(hdr))
nai_vals = None
for cname, Cm, gm in cands:
    vals = [100 * exact_acc(Gt, Cm, gm, tau_true=tt, het_scales=hs) for _, Gt, tt, hs in regimes]
    if nai_vals is None: nai_vals = np.array(vals)
    diff_min = float(np.min(np.array(vals) - nai_vals))
    kl2 = kl_lse(LSE_p2, Z2 @ Cm.T + gm[None, :])
    kla = kl_lse(LSE_all, Z_all @ Cm.T + gm[None, :])
    p1 = " ".join([f"{v:9.2f}" for v in vals[:6]])
    p2 = " ".join([f"{v:9.2f}" for v in vals[6:]])
    print(f"{cname:20s} | {p1} | {p2} | {np.mean(vals):5.2f} | {diff_min:+5.2f} | {kl2:.3f} {kla:.3f}")
