# WHY: Minimize the closed-form weight-only convex Jensen/Chernoff objectives J(C, gamma) and U(C, gamma) from Gram matrix G and evaluate exact MVN-CDF accuracy across regimes.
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

# Trunk50 covariance (weights only)
def conv_cov_step(C_in, W_conv, groups=1, smooth_frac=0.5):
    Co, Cig, kh, kw = W_conv.shape
    C_white = np.zeros((Co, Co))
    C_smooth = np.zeros((Co, Co))
    if groups == 1:
        for i in range(kh):
            for j in range(kw):
                M = W_conv[:, :, i, j]
                C_white += M @ C_in @ M.T
        Ms = W_conv.sum(axis=(2, 3))
        C_smooth = Ms @ C_in @ Ms.T
    else:
        og = Co // groups
        for g in range(groups):
            r0, r1 = g * og, (g + 1) * og
            c0, c1 = g * Cig, (g + 1) * Cig
            Cg_in = C_in[c0:c1, c0:c1]
            for i in range(kh):
                for j in range(kw):
                    M = W_conv[r0:r1, :, i, j]
                    C_white[r0:r1, r0:r1] += M @ Cg_in @ M.T
            Ms = W_conv[r0:r1].sum(axis=(2, 3))
            C_smooth[r0:r1, r0:r1] = Ms @ Cg_in @ Ms.T
    return (1.0 - smooth_frac) * C_white + smooth_frac * (C_smooth / (kh * kw))

C_tr = np.array([[1.0, 0.7, 0.6], [0.7, 1.0, 0.7], [0.6, 0.7, 1.0]])
C_tr = 0.5 * conv_cov_step(C_tr, W["conv1_w"], 1, 0.5)
C_tr = 0.5 * conv_cov_step(C_tr, W["conv2_w"], 1, 0.5)
C_tr = 0.5 * conv_cov_step(C_tr, W["conv3_w"], 1, 0.5)
C4 = conv_cov_step(C_tr, W["conv4_w"], 4, 0.5)
W4_full = np.zeros((96, 96))
for g in range(4):
    W4_full[g*24:(g+1)*24, g*24:(g+1)*24] = W["conv4_w"][g*24:(g+1)*24, :, 1, 1]
C_tr = 0.5 * (C_tr + C4 + C_tr @ W4_full.T + W4_full @ C_tr)
C_tr = 0.5 * conv_cov_step(C_tr, W["conv5_w"], 1, 0.5)
C_tr = 0.5 * conv_cov_step(C_tr, W["conv6_w"], 1, 0.5)
S_Trunk = np.outer(p0, p0) * (W1 @ C_tr @ W1.T)

d1 = np.load("/work/pass_1.npz")
Cov_h_emp = np.cov(d1["source__fc1"][4:].astype(np.float64).T, ddof=1)
Cov_h_emp_reg = Cov_h_emp + 0.1 * (np.trace(Cov_h_emp) / 128.0) * np.eye(128)

G_bases = {}
for name, S in [("I", np.eye(128)), ("PW1W1TP", S_P), ("Trunk50", S_Trunk), ("EmpReg", Cov_h_emp_reg)]:
    Gb = W2_c @ S @ W2_c.T
    G_bases[name] = Gb / np.mean(np.diag(Gb))

# IMPORTANT: Shift invariance constraint!
# Notice that if we add any scalar shift to z_v (which happens because z_v is only defined up to a global constant!),
# then (C z)_k shifts by (sum_v C_{k,v}) * const!
# THEREFORE, for shift-invariance under the unknown constant offset of z (and of W2's mean row!),
# ALL 10 ROWS OF C MUST HAVE THE EXACT SAME ROW SUM!!
# Let's enforce C @ 1_20 = s_row * 1_10 (specifically, parameterize C = s_row * A + C_zero where C_zero @ 1_20 = 0,
# or simply enforce sum_v C_{k,v} = 0 for all k, since A @ 1 = 1 and subtracting mean row from C preserves differences!).
# Wait: check! In s_k - s_c = (C_k - C_c) z + (gamma_k - gamma_c),
# shift-invariance of s_k - s_c requires (C_k - C_c) @ 1_20 = 0  <=>  sum_v C_{k,v} = const (same for all k)!
# So we MUST constrain C @ 1_20 = const * 1_10!! (Or equivalently work in the 19-dim centered basis: C_k @ 1 = 0!)
# WAIT A SECOND! Check that! If C_k @ 1_20 = 0 for all k:
# Then C @ W2_c == C @ W2 identically (since W2 - W2_c is rank-1 along 1_20!),
# AND C @ z is 100% INVARIANT to adding any constant to z!
# Let's verify: for Naive A, A @ 1_20 = 1_10, so A_c = A - 0.05 * 1_{10x20} has A_c @ 1_20 = 0 and gives IDENTICAL argmax!

# Basis Q19 (20, 19) orthogonal to 1_20:
ones20 = np.ones((20, 1)) / np.sqrt(20.0)
Q19 = np.linalg.svd(np.eye(20) - ones20 @ ones20.T)[0][:, :19]  # (20, 19), Q19^T 1 = 0

def solve_chernoff_head(G_des, mode="jensen_ce", reg_C=0.0):
    # Parameterize C = Theta @ Q19.T where Theta is (10, 19) -> guarantees C @ 1_20 = 0!
    # Also gamma is (10,) with sum = 0 (we'll add tiny 1e-8 ridge on sum(Theta,0) and sum(gamma) to fix gauge)
    Ez = G_des - 0.5 * np.diag(G_des)[:, None]  # (20, 20): Ez[v, u]
    Ez_q = Q19.T @ Ez                           # (19, 20)
    G_q = Q19.T @ G_des @ Q19                   # (19, 19)
    cls_idx = np.array([breed_to_cls[u] for u in range(20)])

    def loss_and_grad(x):
        Th = x[:190].reshape(10, 19)
        gam = x[190:].reshape(10)
        # Center Th across classes (gauge)
        # Es[k, u] = (Th @ Ez_q)[k, u] + gam[k]
        Es = Th @ Ez_q + gam[:, None]           # (10, 20)
        # Omega[k, c] = (Th @ G_q @ Th.T)[k, c]
        TG = Th @ G_q                           # (10, 19)
        Om = TG @ Th.T                          # (10, 10)
        dOm = np.diag(Om)
        # Pairwise variance matrix Vmat[k, c] = Om[k,k] + Om[c,c] - 2 Om[k,c]
        Vmat = dOm[:, None] + dOm[None, :] - 2.0 * Om  # (10, 10)

        # For each breed u with true class c = cls_idx[u]:
        # E_ku = (Es[k, u] - Es[c, u]) + 0.5 * Vmat[k, c]
        E_ku = Es - Es[cls_idx, np.arange(20)][None, :] + 0.5 * Vmat[:, cls_idx]  # (10, 20)

        if mode == "jensen_ce":
            # L = (1/20) sum_u logsumexp_k(E_ku)
            mx = E_ku.max(axis=0, keepdims=True)
            ex = np.exp(E_ku - mx)
            Z = ex.sum(axis=0, keepdims=True)
            loss = np.mean(mx + np.log(Z))
            W_ku = (ex / Z) / 20.0              # (10, 20), sum_k W_ku = 1/20
        elif mode == "chernoff_ub":
            # U = (1/20) sum_u sum_{k != c(u)} exp(E_ku)
            E_mask = E_ku.copy()
            E_mask[cls_idx, np.arange(20)] = -1e9
            ex = np.exp(np.clip(E_mask, -50, 50))
            loss = np.sum(ex) / 20.0
            W_ku = ex / 20.0                    # (10, 20), W_{c(u), u} = 0

        # Gauge fixing (tiny) + optional L2 reg on C
        mean_Th = Th.mean(axis=0, keepdims=True)
        loss += 1e-6 * np.sum(mean_Th**2) + 1e-6 * (gam.mean()**2)
        if reg_C > 0:
            loss += 0.5 * reg_C * np.sum(Th**2)

        # Gradients!
        # dL/dE_ku = W_ku
        # Recall E_ku = Es[k,u] - Es[c(u),u] + 0.5*(Om[k,k] + Om[c(u),c(u)] - 2 Om[k,c(u)])
        # 1. Grad w.r.t. Es:
        dEs = W_ku.copy()
        w_sum_u = W_ku.sum(axis=0)              # (20,)
        for u in range(20):
            dEs[cls_idx[u], u] -= w_sum_u[u]
        dgam = dEs.sum(axis=1) + 2e-6 * gam.mean() / 10.0
        dTh = dEs @ Ez_q.T

        # 2. Grad w.r.t. Om:
        # Collect weight per (k, c) pair: M_kc = sum_{u: cls(u)=c} W_ku
        M_kc = np.zeros((10, 10))
        for u in range(20):
            M_kc[:, cls_idx[u]] += W_ku[:, u]
        # d(0.5 * sum_{k,c} M_kc * (Om_kk + Om_cc - 2 Om_kc)) / dOm:
        # For diagonal Om_aa: 0.5 * (sum_c M_{a,c} + sum_k M_{k,a})
        # For off-diag Om_kc: -M_kc -> symmetrize: -0.5*(M_kc + M_kc^T)
        # Since Om = Th G_q Th^T, d(tr(S Om))/dTh = (S + S^T) Th G_q = 2 S_sym TG
        S_om = np.diag(0.5 * (M_kc.sum(axis=1) + M_kc.sum(axis=0))) - 0.5 * (M_kc + M_kc.T)
        dTh += 2.0 * S_om @ TG
        dTh += 2e-6 * mean_Th / 10.0
        if reg_C > 0:
            dTh += reg_C * Th

        return float(loss), np.concatenate([dTh.ravel(), dgam.ravel()])

    # Init at 0.5 * A (projected to Q19)
    Th0 = (0.5 * A) @ Q19
    Th0 -= Th0.mean(axis=0, keepdims=True)
    x0 = np.concatenate([Th0.ravel(), np.zeros(10)])
    res = minimize(loss_and_grad, x0, jac=True, method="L-BFGS-B", options={"gtol": 1e-11, "ftol": 1e-14, "maxiter": 1000})
    Th_opt = res.x[:190].reshape(10, 19)
    Th_opt -= Th_opt.mean(axis=0, keepdims=True)
    gam_opt = res.x[190:].reshape(10)
    gam_opt -= gam_opt.mean()
    C_opt = Th_opt @ Q19.T  # (10, 20), C_opt @ 1_20 = 0
    # Rescale C_opt and gam_opt by 2.0 so diagonal average ~ 0.5 (comparable scale to A!)
    # Wait: scale doesn't change argmax! Let's scale by 2.0 for readability
    return 2.0 * C_opt, 2.0 * gam_opt, res.fun, res.success

# Check 20-class sanity: verify gradient numerically first!
G_test = G_bases["PW1W1TP"] * 8.0
C_j, g_j, f_j, ok_j = solve_chernoff_head(G_test, "jensen_ce")
C_u, g_u, f_u, ok_u = solve_chernoff_head(G_test, "chernoff_ub")
print(f"Jensen CE opt: ok={ok_j}, loss={f_j:.5f}, ||C||_F={np.linalg.norm(C_j):.3f}, gam={np.round(g_j, 3)}")
print(f"Chernoff UB opt: ok={ok_u}, loss={f_u:.5f}, ||C||_F={np.linalg.norm(C_u):.3f}, gam={np.round(g_u, 3)}")

# Inspect row norms of V = C @ W2_c and diagonal/pair weights of C_j!
print("\nInspect C_j (Jensen CE on PW1W1TP, q=8): own-pair weights (c_u1, c_u2), sum, ||v_c||_I, ||v_c||_S, gamma:")
for cid, (u, v) in enumerate(pairs):
    vc = C_j[cid] @ W2_c
    nI = np.linalg.norm(vc)
    nS = np.sqrt(vc @ S_P @ vc)
    print(f"  c{cid} ({breeds[u]:8s}/{breeds[v]:8s}): w_u1={C_j[cid,u]:+.3f}, w_u2={C_j[cid,v]:+.3f}, sum={C_j[cid,u]+C_j[cid,v]:+.3f} | "
          f"||v||_I={nI:.3f}, ||v||_S={nS:.3f} | gam={g_j[cid]:+.3f}")

# Now evaluate exact 9-dim MVN-CDF across all 8 regimes!
def exact_acc_C_gamma(G_true, C_mat, gamma, tau_true=1.0, seed=0):
    G_tilde = G_true / tau_true
    Ez = G_tilde - 0.5 * np.diag(G_tilde)[:, None]
    Es = C_mat @ Ez + gamma[:, None]
    Cs = C_mat @ G_true @ C_mat.T
    accs = []
    for u in range(20):
        c = breed_to_cls[u]
        others = [k for k in range(10) if k != c]
        mu_m = np.array([Es[c, u] - Es[k, u] for k in others])
        T = np.zeros((9, 10))
        for j, k in enumerate(others):
            T[j, c] = 1.0
            T[j, k] = -1.0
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
    return float(np.mean(accs))

def lda_C_gamma(G_des, alpha):
    MG = A @ G_des @ B.T
    DG = B @ G_des @ B.T
    K = alpha * MG @ np.linalg.inv(np.eye(10) + alpha * DG)
    C_mat = A - K @ B
    DD = np.diag(DG)
    MD_diag = np.diag(MG)
    gamma = 0.125 * DD + 0.5 * np.sum(K * MG, axis=1) - K @ MD_diag
    gamma -= gamma.mean()
    return C_mat, gamma

candidates = [
    ("Naive (C=A, gam=0)", A, np.zeros(10)),
    ("LDA(PW1W,q=6,a=0.025)", *lda_C_gamma(G_bases["PW1W1TP"] * 6.0, 0.025)),
    ("LDA(PW1W,q=8,a=0.025)", *lda_C_gamma(G_bases["PW1W1TP"] * 8.0, 0.025)),
    ("LDA(I,q=8,a=0.025)", *lda_C_gamma(G_bases["I"] * 8.0, 0.025)),
]
for d_name in ["PW1W1TP", "I", "Trunk50"]:
    for q_des in [6.0, 8.0, 10.0]:
        if d_name == "Trunk50" and q_des != 8.0: continue
        Cj, gj, _, _ = solve_chernoff_head(G_bases[d_name] * q_des, "jensen_ce")
        candidates.append((f"JenCE({d_name[:4]},q={q_des:g})", Cj, gj))
        if q_des == 8.0:
            Cu, gu, _, _ = solve_chernoff_head(G_bases[d_name] * q_des, "chernoff_ub")
            candidates.append((f"ChUB({d_name[:4]},q={q_des:g})", Cu, gu))

regimes = [
    ("PW1W1TP",  6.0, 1.0),
    ("PW1W1TP",  8.0, 1.0),
    ("PW1W1TP", 12.0, 1.0),
    ("PW1W1TP",  8.0, 1.5),
    ("I",        8.0, 1.0),
    ("I",       12.0, 1.0),
    ("Trunk50",  8.0, 1.0),
    ("EmpReg",   8.0, 1.0),
]
col_hdrs = [f"{m[:4]}({qt:g},{t:g})" for m, qt, t in regimes]
header = f"{'Candidate':24s} | " + " | ".join([f"{h:>10s}" for h in col_hdrs]) + " |  MEAN |  MIN"
print("\nExact 10-class MVN-CDF accuracy (%) across ground-truth regimes:")
print(header)
print("-" * len(header))
for cname, C_mat, gam in candidates:
    vals = [100 * exact_acc_C_gamma(G_bases[m] * (qt * t), C_mat, gam, tau_true=t) for m, qt, t in regimes]
    print(f"{cname:24s} | " + " | ".join([f"{v:10.2f}" for v in vals]) + f" | {np.mean(vals):5.2f} | {np.min(vals):5.2f}")
