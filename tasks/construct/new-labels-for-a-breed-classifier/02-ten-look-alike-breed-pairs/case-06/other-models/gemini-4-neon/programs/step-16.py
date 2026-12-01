# WHY: Compare per-breed exact MVN-CDF accuracy and matrix structure of LDA(a=0.025), ChUB, and exact closed-form Gaussian union-bound optimum from G.
import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm, multivariate_normal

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
W1 = W["fc1_w"].astype(np.float64)
b1 = W["fc1_b"].astype(np.float64)
W2_c = W2 - W2.mean(axis=0, keepdims=True)

A = np.zeros((10, 20))
B = np.zeros((10, 20))
for cid, (u, v) in enumerate(pairs):
    A[cid, u] = 0.5; A[cid, v] = 0.5
    B[cid, u] = 1.0; B[cid, v] = -1.0

s_w1 = 0.8 * np.linalg.norm(W1, axis=1)
p0 = norm.cdf(b1 / (s_w1 + 1e-12))
S_P = np.outer(p0, p0) * (W1 @ W1.T)

ones20 = np.ones((20, 1)) / np.sqrt(20.0)
Q19 = np.linalg.svd(np.eye(20) - ones20 @ ones20.T)[0][:, :19]

def get_G_base(S):
    Gb = W2_c @ S @ W2_c.T
    return Gb / np.mean(np.diag(Gb))

G_P = get_G_base(S_P)
G_I = get_G_base(np.eye(128))
d1 = np.load("/work/pass_1.npz")
Cov_h_emp = np.cov(d1["source__fc1"][4:].astype(np.float64).T, ddof=1)
G_E = get_G_base(Cov_h_emp + 0.1 * (np.trace(Cov_h_emp)/128.0) * np.eye(128))

def lda_C_gamma(G_des, alpha=0.025):
    MG = A @ G_des @ B.T
    DG = B @ G_des @ B.T
    K = alpha * MG @ np.linalg.inv(np.eye(10) + alpha * DG)
    C_mat = A - K @ B
    C_mat = C_mat - C_mat.mean(axis=0, keepdims=True)
    # Also ensure C_mat @ 1 = 0 (already C_mat @ 1 = 0 after subtracting row mean of C_mat? Wait: row sums of A-KB are 1, so subtracting mean across rows gives row sums 0!)
    DD = np.diag(DG)
    MD_diag = np.diag(MG)
    gamma = 0.125 * DD + 0.5 * np.sum(K * MG, axis=1) - K @ MD_diag
    gamma -= gamma.mean()
    return C_mat, gamma

def solve_exact_ub(G_des, init_C, init_gam):
    # Minimize exact closed-form Gaussian pairwise error union bound:
    #   (1/20) sum_u sum_{k != c(u)} Phi( -(m_c - m_k) / sqrt(Var(s_c - s_k)) )
    # Note: scale-invariant, so fix ||Th||_F^2 softly near init norm for numerical conditioning
    Ez = G_des - 0.5 * np.diag(G_des)[:, None]
    Ez_q = Q19.T @ Ez
    G_q = Q19.T @ G_des @ Q19
    Th0 = init_C @ Q19
    target_norm2 = np.sum(Th0**2)

    def loss_and_grad(x):
        Th = x[:190].reshape(10, 19)
        gam = x[190:].reshape(10)
        Es = Th @ Ez_q + gam[:, None]
        TG = Th @ G_q
        Om = TG @ Th.T
        dOm = np.diag(Om)
        Vmat = np.maximum(dOm[:, None] + dOm[None, :] - 2.0 * Om, 1e-10)
        Smat = np.sqrt(Vmat)

        # Margins: M_ku = Es[c(u), u] - Es[k, u]
        M_ku = Es[cls_idx, np.arange(20)][None, :] - Es   # (10, 20)
        S_ku = Smat[:, cls_idx]                           # (10, 20)
        Z_ku = M_ku / S_ku                                # (10, 20)
        # Mask k == c(u)
        mask = np.ones((10, 20), dtype=bool)
        mask[cls_idx, np.arange(20)] = False

        probs = np.where(mask, norm.sf(Z_ku), 0.0)
        loss = np.sum(probs) / 20.0
        # Small gauge terms (row-mean zero, gamma-mean zero, norm stability)
        mean_Th = Th.mean(axis=0, keepdims=True)
        norm_err = np.sum(Th**2) - target_norm2
        loss += 1e-4 * np.sum(mean_Th**2) + 1e-4 * (gam.mean()**2) + 1e-4 * (norm_err**2)

        # d(Phi(-z))/dz = -phi(z)
        dZ = np.where(mask, -norm.pdf(Z_ku) / 20.0, 0.0)
        dM = dZ / S_ku
        dS = -dZ * M_ku / (S_ku**2)
        dV_ku = dS / (2.0 * S_ku)

        # Grad w.r.t. Es: M_ku = Es[c(u), u] - Es[k, u]
        dEs = -dM
        for u in range(20):
            dEs[cls_idx[u], u] += dM[:, u].sum()
        dgam = dEs.sum(axis=1) + 2e-4 * gam.mean() / 10.0
        dTh = dEs @ Ez_q.T

        # Grad w.r.t. Om from Vmat[k, c]
        M_kc = np.zeros((10, 10))
        for u in range(20):
            M_kc[:, cls_idx[u]] += dV_ku[:, u]
        # d(sum M_kc (Om_kk + Om_cc - 2 Om_kc))/dOm
        S_om = np.diag(M_kc.sum(axis=1) + M_kc.sum(axis=0)) - (M_kc + M_kc.T)
        dTh += 2.0 * S_om @ TG
        dTh += 2e-4 * mean_Th / 10.0 + 4e-4 * norm_err * Th
        return float(loss), np.concatenate([dTh.ravel(), dgam.ravel()])

    x0 = np.concatenate([Th0.ravel(), init_gam.ravel()])
    res = minimize(loss_and_grad, x0, jac=True, method="L-BFGS-B", options={"gtol": 1e-9, "ftol": 1e-13, "maxiter": 1000})
    Th_opt = res.x[:190].reshape(10, 19)
    Th_opt -= Th_opt.mean(axis=0, keepdims=True)
    gam_opt = res.x[190:].reshape(10)
    gam_opt -= gam_opt.mean()
    return Th_opt @ Q19.T, gam_opt, res.fun, res.success

def exact_acc_detail(G_true, C_mat, gamma, seed=0):
    Ez = G_true - 0.5 * np.diag(G_true)[:, None]
    Es = C_mat @ Ez + gamma[:, None]
    Cs = C_mat @ G_true @ C_mat.T
    accs = []
    for u in range(20):
        c = breed_to_cls[u]
        others = [k for k in range(10) if k != c]
        mu_m = np.array([Es[c, u] - Es[k, u] for k in others])
        T = np.zeros((9, 10))
        for j, k in enumerate(others):
            T[j, c] = 1.0; T[j, k] = -1.0
        Sig_m = T @ Cs @ T.T
        sd = np.sqrt(np.maximum(np.diag(Sig_m), 1e-12))
        upper = mu_m / sd
        Corr = Sig_m / np.outer(sd, sd)
        Corr = 0.5 * (Corr + Corr.T)
        w_e, v_e = np.linalg.eigh(Corr)
        w_e = np.maximum(w_e, 1e-6)
        Corr = (v_e * w_e) @ v_e.T
        Corr /= np.sqrt(np.outer(np.diag(Corr), np.diag(Corr)))
        p = multivariate_normal.cdf(upper, mean=np.zeros(9), cov=Corr, maxpts=15000, abseps=3e-4, releps=3e-4, rng=seed + u)
        accs.append(float(p))
    return float(np.mean(accs)), np.array(accs)

def exact_oracle_detail(G_true, seed=100):
    Ez = G_true - 0.5 * np.diag(G_true)[:, None]
    accs = []
    for u in range(20):
        c = breed_to_cls[u]
        others = [v for v in range(20) if breed_to_cls[v] != c]
        mu_m = np.array([Ez[u, u] - Ez[v, u] for v in others])
        T = np.zeros((18, 20))
        for j, v in enumerate(others):
            T[j, u] = 1.0; T[j, v] = -1.0
        Sig_m = T @ G_true @ T.T
        sd = np.sqrt(np.maximum(np.diag(Sig_m), 1e-12))
        upper = mu_m / sd
        Corr = Sig_m / np.outer(sd, sd)
        Corr = 0.5 * (Corr + Corr.T)
        w_e, v_e = np.linalg.eigh(Corr)
        w_e = np.maximum(w_e, 1e-6)
        Corr = (v_e * w_e) @ v_e.T
        Corr /= np.sqrt(np.outer(np.diag(Corr), np.diag(Corr)))
        p = multivariate_normal.cdf(upper, mean=np.zeros(18), cov=Corr, maxpts=15000, abseps=5e-4, releps=5e-4, rng=seed + u)
        accs.append(float(p))
    return float(np.mean(accs)), np.array(accs)

# Solve ExactUB on PW1W1TP q=8 and q=12
C_lda8, g_lda8 = lda_C_gamma(G_P * 8.0, 0.025)
C_ub8, g_ub8, f_ub8, ok_ub8 = solve_exact_ub(G_P * 8.0, C_lda8, g_lda8)
C_lda12, g_lda12 = lda_C_gamma(G_P * 12.0, 0.025)
C_ub12, g_ub12, f_ub12, ok_ub12 = solve_exact_ub(G_P * 12.0, C_lda12, g_lda12)

print(f"ExactUB(q=8): ok={ok_ub8}, UB_err={100*f_ub8:.2f}% | cos(C_ub8, C_lda8)={np.sum(C_ub8*C_lda8)/(np.linalg.norm(C_ub8)*np.linalg.norm(C_lda8)):.4f}, corr(gam)={np.corrcoef(g_ub8, g_lda8)[0,1]:.4f}")
print(f"  g_lda8 = {np.round(g_lda8, 3)}")
print(f"  g_ub8  = {np.round(g_ub8, 3)}")
print(f"ExactUB(q=12): ok={ok_ub12}, UB_err={100*f_ub12:.2f}% | cos(C_ub12, C_lda12)={np.sum(C_ub12*C_lda12)/(np.linalg.norm(C_ub12)*np.linalg.norm(C_lda12)):.4f}")

# Per-breed breakdown on PW1W1TP q=8!
m_orc, a_orc = exact_oracle_detail(G_P * 8.0)
m_nai, a_nai = exact_acc_detail(G_P * 8.0, A - A.mean(0, keepdims=True), np.zeros(10))
m_lda, a_lda = exact_acc_detail(G_P * 8.0, C_lda8, g_lda8)
m_ub8, a_ub8 = exact_acc_detail(G_P * 8.0, C_ub8, g_ub8)

print(f"\nPer-breed 10-class accuracy (%) on PW1W1TP (q=8):")
print(f"{'Breed':10s} {'Cls':>3s} | {'Oracle':>7s} {'Naive':>7s} {'LDA.025':>7s} {'ExactUB':>7s} | {'LDA-Nai':>7s} {'UB-LDA':>7s} {'Orc-UB':>7s}")
for u in range(20):
    print(f"{breeds[u]:10s}  c{breed_to_cls[u]}  | {100*a_orc[u]:7.2f} {100*a_nai[u]:7.2f} {100*a_lda[u]:7.2f} {100*a_ub8[u]:7.2f} | "
          f"{100*(a_lda[u]-a_nai[u]):+7.2f} {100*(a_ub8[u]-a_lda[u]):+7.2f} {100*(a_orc[u]-a_ub8[u]):+7.2f}")
print(f"{'MEAN':10s}     | {100*m_orc:7.2f} {100*m_nai:7.2f} {100*m_lda:7.2f} {100*m_ub8:7.2f} | "
      f"{100*(m_lda-m_nai):+7.2f} {100*(m_ub8-m_lda):+7.2f} {100*(m_orc-m_ub8):+7.2f}")

# Cross-regime check of ExactUB vs LDA
print("\nCross-regime comparison (PW1W q=6,8,12; I q=8,12; EmpReg q=8):")
for name, Cm, gm in [
    ("Naive", A - A.mean(0, keepdims=True), np.zeros(10)),
    ("LDA(PW1W,q=6)", *lda_C_gamma(G_P * 6.0, 0.025)),
    ("LDA(PW1W,q=8)", C_lda8, g_lda8),
    ("ExactUB(PW1W,q=8)", C_ub8, g_ub8),
    ("ExactUB(PW1W,q=12)", C_ub12, g_ub12),
]:
    vals = [100 * exact_acc_detail(Gm, Cm, gm)[0] for Gm in [G_P*6, G_P*8, G_P*12, G_I*8, G_I*12, G_E*8]]
    print(f"  {name:20s}: " + "  ".join([f"{v:6.2f}" for v in vals]) + f" | mean={np.mean(vals):6.2f}")
