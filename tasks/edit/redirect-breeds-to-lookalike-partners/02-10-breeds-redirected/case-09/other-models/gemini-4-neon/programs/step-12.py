# WHY: Inspect the 10x20 mixing matrices A, per-breed margins, and cross-SNR performance of suppress-R-only, naive W_bar, Pooled LDA, and Chernoff-MGF purely from weights.
import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm

breeds = [
    "Abyssinian", "Bengal", "Birman", "Bombay", "Egyptian Mau",
    "Maine Coon", "Persian", "Ragdoll", "Russian Blue", "Siamese",
    "Beagle", "English Cocker Spaniel", "English Setter", "German Shorthaired Pointer",
    "Great Pyrenees", "Havanese", "Miniature Pinscher", "Pug",
    "Samoyed", "Yorkshire Terrier"
]
redirect = W["redirect"].astype(int)
fc2_w = W["fc2_w"].astype(np.float64)
fc2_b = W["fc2_b"].astype(np.float64)
fc1_w = W["fc1_w"].astype(np.float64)

fc2_wc = fc2_w - fc2_w.mean(axis=0, keepdims=True)
fc2_bc = fc2_b - fc2_b.mean()

y_of_c = np.zeros(20, dtype=int)
is_R = np.zeros(20, dtype=bool)
for k, (r, t) in enumerate(redirect):
    y_of_c[r] = k
    y_of_c[t] = k
    is_R[r] = True

ones_u = np.ones(128) / np.sqrt(128.0)
W_orth = fc2_wc - np.outer(fc2_wc @ ones_u, ones_u)
eff_bias_w = fc2_wc @ ones_u
b20_orig = eff_bias_w * 7.459 + fc2_bc  # original effective bias at h.ones_u = 7.459

U_o, s_o, Vt_o = np.linalg.svd(W_orth, full_matrices=False)
V19 = Vt_o[:19]
W20_19 = W_orth @ V19.T

W_bar_19 = np.array([0.5 * (W20_19[r] + W20_19[t]) for r, t in redirect])
W_T_19 = np.array([W20_19[t] for r, t in redirect])
D_19 = np.array([0.5 * (W20_19[r] - W20_19[t]) for r, t in redirect])
b_bar_orig = np.array([0.5 * (b20_orig[r] + b20_orig[t]) for r, t in redirect])
b_bar_orig -= b_bar_orig.mean()
b_T_orig = np.array([b20_orig[t] for r, t in redirect])
b_T_orig -= b_T_orig.mean()

U1, s1, _ = np.linalg.svd(fc1_w, full_matrices=False)
M_I_raw = np.eye(128)
M_half_raw = (U1 * s1[None, :]) @ U1.T
M_fc1_raw = fc1_w @ fc1_w.T

def build_lda(S19, damp=1.0):
    K = (10.0 / damp) * np.eye(10) + D_19 @ S19 @ D_19.T
    W_lda = W_bar_19 - (W_bar_19 @ S19 @ D_19.T) @ np.linalg.solve(K, D_19)
    b_lda = -0.5 * np.sum((W_bar_19 @ S19) * W_lda, axis=1)
    b_lda -= b_lda.mean()
    return W_lda, b_lda

def build_chernoff(Mu, S19, reg=1e-7):
    x0 = np.concatenate([0.5 * W_bar_19.ravel(), np.zeros(10)])
    def obj_grad(x):
        Wp = x[:190].reshape(10, 19)
        cp = x[190:]
        M_sc = Mu @ Wp.T + cp[None, :]
        WS = Wp @ S19
        Gp = WS @ Wp.T
        dp = np.diag(Gp)
        V = dp[:, None] + dp[None, :] - 2.0 * Gp
        own_sc = M_sc[np.arange(20), y_of_c][:, None]
        F = (M_sc - own_sc) + 0.5 * V[y_of_c, :]
        fmax = np.max(F, axis=1, keepdims=True)
        E_f = np.exp(F - fmax)
        sum_E = np.sum(E_f, axis=1, keepdims=True)
        loss = np.mean(fmax[:, 0] + np.log(sum_E[:, 0])) + 0.5 * reg * (np.sum(Wp**2) + np.sum(cp**2))
        P = (E_f / sum_E) / 20.0
        dM = P.copy()
        dM[np.arange(20), y_of_c] -= 1.0 / 20.0
        g_Wp = dM.T @ Mu + reg * Wp
        g_cp = np.sum(dM, axis=0) + reg * cp
        A = np.zeros((10, 10))
        np.add.at(A, y_of_c, P)
        B = A + A.T
        g_Wp += (np.sum(B, axis=1)[:, None] * WS) - (B @ WS)
        return loss, np.concatenate([g_Wp.ravel(), g_cp])
    res = minimize(obj_grad, x0, jac=True, method="L-BFGS-B", options={"gtol": 1e-11, "ftol": 1e-15, "maxiter": 1500})
    Wp = res.x[:190].reshape(10, 19)
    cp = res.x[190:]
    Wp = 2.0 * (Wp - Wp.mean(axis=0, keepdims=True))
    cp = 2.0 * (cp - cp.mean())
    return Wp, cp

def eval_detailed(Wp, cp, Mu, S19):
    M_sc = Mu @ Wp.T + cp[None, :]
    WS = Wp @ S19
    Gp = WS @ Wp.T
    dp = np.diag(Gp)
    V = np.maximum(dp[:, None] + dp[None, :] - 2.0 * Gp, 1e-12)
    acc = np.zeros(20)
    minz = np.zeros(20)
    worst_j = np.zeros(20, dtype=int)
    for c in range(20):
        k = y_of_c[c]
        zs = np.full(10, np.inf)
        for j in range(10):
            if j == k: continue
            zs[j] = (M_sc[c, k] - M_sc[c, j]) / np.sqrt(V[k, j])
        worst_j[c] = int(np.argmin(zs))
        minz[c] = zs[worst_j[c]]
        acc[c] = np.prod(norm.cdf(np.delete(zs, k)))
    return acc, minz, worst_j

# Check across SNR scales of M=I (base scale=7.97) and M=half (base scale=3.52): multipliers [1x, 2x, 3x, 5x]
# NOTE: Wait! In Gaussian LDA h ~ N(Sigma w_c, Sigma), scaling Sigma by m scales BOTH mu_c AND Sigma by m,
#       so Mahalanobis distance^2 scales by m (z-scores scale by sqrt(m))!
#       AND original model bias b_20 = -0.5 * diag(W20 S19 W20^T) ALSO scales by m!
print("=== Effect of SNR multiplier m on M=I (base=7.97) and M=half (base=3.52) ===")
for mname, M_raw, base_sc in [("I", M_I_raw, 7.971), ("half", M_half_raw, 3.522)]:
    S_base = base_sc * (V19 @ M_raw @ V19.T)
    print(f"\n--- Metric M={mname} (base scale={base_sc:.3f}) ---")
    for mult in [1.0, 2.0, 3.5, 6.0]:
        S19 = mult * S_base
        Mu = W20_19 @ S19
        b20_model = -0.5 * np.diag(W20_19 @ S19 @ W20_19.T)
        b20_model -= b20_model.mean()
        b_bar_model = np.array([0.5*(b20_model[r]+b20_model[t]) for r,t in redirect])
        b_T_model = np.array([b20_model[t] for r,t in redirect])
        # Orig 20-way accuracy proxy
        G20 = W20_19 @ S19 @ W20_19.T
        D2 = np.diag(G20)[:, None] + np.diag(G20)[None, :] - 2*G20
        np.fill_diagonal(D2, np.inf)
        acc20 = np.mean(np.prod(norm.cdf(0.5 * np.sqrt(D2)), axis=1)) * 100

        W_lda, b_lda = build_lda(S19)
        W_ch, b_ch = build_chernoff(Mu, S19)
        # Also evaluate FIXED base-scale (mult=1) LDA and Chernoff (to test robustness to wrong SNR assumption!)
        W_lda1, b_lda1 = build_lda(S_base)
        W_ch1, b_ch1 = build_chernoff(W20_19 @ S_base, S_base)

        print(f"  [mult={mult:.1f}, orig 20-way indep_acc={acc20:4.1f}%]")
        for label, Wc, bc in [
            ("Suppress-R only (model b)", W_T_19, b_T_model),
            ("Naive W_bar (model b_bar)", W_bar_19, b_bar_model),
            ("Naive W_bar (b=0)        ", W_bar_19, np.zeros(10)),
            ("LDA (matched mult)       ", W_lda, b_lda),
            ("Chernoff (matched mult)  ", W_ch, b_ch),
            ("LDA (fixed mult=1, b*m)  ", W_lda1, b_lda1 * mult),
            ("Chernoff (fixed m=1, b*m)", W_ch1, b_ch1 * mult),
            ("LDA (fixed mult=1, b=b1) ", W_lda1, b_lda1),
            ("Chernoff (fixed m=1,b=b1)", W_ch1, b_ch1),
        ]:
            acc, minz, _ = eval_detailed(Wc, bc, Mu, S19)
            print(f"    {label}: R={acc[is_R].mean()*100:5.1f}%, T={acc[~is_R].mean()*100:5.1f}%, min_z={minz.min():+5.2f}")

# Inspect per-breed breakdown at mult=3.5 (realistic ~70-80% 20-way accuracy!) for M=half!
S19 = 3.5 * 3.522 * (V19 @ M_half_raw @ V19.T)
Mu = W20_19 @ S19
b20_model = -0.5 * np.diag(W20_19 @ S19 @ W20_19.T); b20_model -= b20_model.mean()
b_bar_model = np.array([0.5*(b20_model[r]+b20_model[t]) for r,t in redirect])
b_T_model = np.array([b20_model[t] for r,t in redirect])
W_lda, b_lda = build_lda(S19)
W_ch, b_ch = build_chernoff(Mu, S19)

acc_sup, mz_sup, _ = eval_detailed(W_T_19, b_T_model, Mu, S19)
acc_nb, mz_nb, _ = eval_detailed(W_bar_19, b_bar_model, Mu, S19)
acc_lda, mz_lda, _ = eval_detailed(W_lda, b_lda, Mu, S19)
acc_ch, mz_ch, _ = eval_detailed(W_ch, b_ch, Mu, S19)

print("\n=== Per-breed accuracy (%) at M=half, mult=3.5 ===")
print(f"{'c':2s} {'Tag':3s} {'Breed':24s} | {'Sup-R':6s} {'NaiveWb':7s} {'LDA':6s} {'Chern':6s} | {'Ch-Sup':6s} {'Ch-Nb':6s}")
for k, (r, t) in enumerate(redirect):
    for tag, c in [("R", r), ("T", t)]:
        print(f"{c:2d} [{tag}] {breeds[c]:24s} | {acc_sup[c]*100:6.1f} {acc_nb[c]*100:7.1f} {acc_lda[c]*100:6.1f} {acc_ch[c]*100:6.1f} | {(acc_ch[c]-acc_sup[c])*100:+6.1f} {(acc_ch[c]-acc_nb[c])*100:+6.1f}")

# Inspect the 10x20 mixing matrix A for LDA and Chernoff (in coordinates of W20_19, i.e., A = W_new @ pinv(W20_19))
P_inv = np.linalg.pinv(W20_19)  # (19, 20)
A_lda = W_lda @ P_inv
A_ch = W_ch @ P_inv
print("\n=== Mixing matrix A_ch (W_ch = A_ch @ W20_19): own (r, t) weights vs largest off-pair weight ===")
for k, (r, t) in enumerate(redirect):
    # Note: since rows of W20_19 sum to 0, center row k of A_ch so mean(A_ch[k]) = 0
    row_c = A_ch[k] - A_ch[k].mean()
    row_l = A_lda[k] - A_lda[k].mean()
    others_c = [(j, row_c[j]) for j in range(20) if j not in (r, t)]
    top_oth = sorted(others_c, key=lambda x: -abs(x[1]))[:3]
    oth_str = ", ".join(f"{j}({v:+.2f})" for j, v in top_oth)
    print(f"  k={k} ({r:2d}->{t:2d}): Chern r={row_c[r]:+.3f}, t={row_c[t]:+.3f} (b={b_ch[k]:+5.2f}) | "
          f"LDA r={row_l[r]:+.3f}, t={row_l[t]:+.3f} (b={b_lda[k]:+5.2f}) | top other: {oth_str}")
