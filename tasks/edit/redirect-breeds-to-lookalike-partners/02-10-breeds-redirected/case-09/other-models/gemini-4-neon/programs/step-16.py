# WHY: Compare Exact Pairwise Expected Logistic Loss (Gauss-Hermite), Chernoff-MGF, and Pooled LDA across stress-test scenarios, check T-vs-R weighting sensitivity, and compare bias implementation directions.
import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm
from numpy.polynomial.hermite import hermgauss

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

def cho_saul_cov(C):
    d = np.sqrt(np.maximum(np.diag(C), 1e-12))
    rho = np.clip(C / np.outer(d, d), -1.0, 1.0)
    theta = np.arccos(rho)
    return (np.outer(d, d) / (2.0 * np.pi)) * (np.sin(theta) + (np.pi - theta) * rho - 1.0)

U1, s1, _ = np.linalg.svd(fc1_w, full_matrices=False)
M_I = np.eye(128)
M_half = (U1 * s1[None, :]) @ U1.T
M_cs = cho_saul_cov(fc1_w @ fc1_w.T)

ones_u = np.ones(128) / np.sqrt(128.0)
H_SCALE = 7.459
b20_orig = (fc2_wc @ ones_u) * H_SCALE + fc2_bc
b20_orig -= b20_orig.mean()

U2, s2, Vt2 = np.linalg.svd(fc2_wc, full_matrices=False)
V19 = Vt2[:19]
W20 = fc2_wc @ V19.T  # (20, 19)
Pinv = np.linalg.pinv(W20)
W_bar = np.array([0.5 * (W20[r] + W20[t]) for r, t in redirect])
D_19 = np.array([0.5 * (W20[r] - W20[t]) for r, t in redirect])

def calib_S0(M_128):
    q = -0.5 * np.einsum('ij,jk,ik->i', fc2_wc, M_128, fc2_wc)
    kappa = np.cov(q, fc2_wc @ ones_u)[0, 1] / np.var(q)
    return (kappa * H_SCALE) * (V19 @ M_128 @ V19.T), kappa

S0_cs, kappa_cs = calib_S0(M_cs)
S0_half, kappa_half = calib_S0(M_half)
S0_I, kappa_I = calib_S0(M_I)

# Exact 15-point Gauss-Hermite nodes/weights for E_{Z~N(0,1)}[f(Z)] = sum_q w_q f(x_q)
gh_x, gh_w = hermgauss(15)
gh_x = gh_x * np.sqrt(2.0)
gh_w = gh_w / np.sqrt(np.pi)

def solve_gh_logistic(Mu, Sigma_W, class_weights=None, mode="pairwise", reg=1e-7):
    """Exact convex closed-form Expected Pairwise Logistic Loss via 15-pt Gauss-Hermite quadrature on (Mu, Sigma_W)."""
    if class_weights is None:
        cw = np.ones(20) / 20.0
    else:
        cw = class_weights / np.sum(class_weights)
    # Initial point near W_bar
    x0 = np.concatenate([W_bar.ravel(), np.zeros(10)])
    # Mask for j != y(c)
    mask = np.ones((20, 10), dtype=bool)
    mask[np.arange(20), y_of_c] = False

    def og(x):
        Wp = x[:190].reshape(10, 19)
        cp = x[190:]
        M_sc = Mu @ Wp.T + cp[None, :]  # (20, 10)
        m_diff = M_sc - M_sc[np.arange(20), y_of_c][:, None]  # (20, 10)
        WS = Wp @ Sigma_W
        Gp = WS @ Wp.T
        dp = np.diag(Gp)
        V = np.maximum(dp[:, None] + dp[None, :] - 2.0 * Gp, 1e-12)  # (10, 10)
        S_std = np.sqrt(V)  # (10, 10)
        s_cj = S_std[y_of_c, :]  # (20, 10)

        # Evaluate E[log(1 + exp(m + s*Z))] and derivatives wrt m and s via Gauss-Hermite!
        # Shape: (20, 10, 15)
        arg = m_diff[:, :, None] + s_cj[:, :, None] * gh_x[None, None, :]
        # Stable softplus: log(1 + exp(arg)) = max(arg, 0) + log(1 + exp(-|arg|))
        sp = np.maximum(arg, 0.0) + np.log1p(np.exp(-np.abs(arg)))
        sig = 1.0 / (1.0 + np.exp(-np.clip(arg, -40.0, 40.0)))

        # Expected loss per (c, j): (20, 10)
        E_sp = np.tensordot(sp, gh_w, axes=([2], [0]))
        dE_dm = np.tensordot(sig, gh_w, axes=([2], [0]))  # E[sig(m + sZ)]
        dE_ds = np.tensordot(sig * gh_x[None, None, :], gh_w, axes=([2], [0]))  # E[Z * sig(m + sZ)] >= 0!

        # Zero out j == y(c)
        E_sp = np.where(mask, E_sp, 0.0)
        dE_dm = np.where(mask, dE_dm, 0.0)
        dE_ds = np.where(mask, dE_ds, 0.0)

        if mode == "pairwise":
            # Sum over j != y(c) weighted by cw[c]
            loss = np.sum(cw[:, None] * E_sp) + 0.5 * reg * (np.sum(Wp**2) + np.sum(cp**2))
            W_m = cw[:, None] * dE_dm  # dL / d(m_diff[c, j])
            W_s = cw[:, None] * dE_ds  # dL / d(s_cj[c, j])
        elif mode == "log_union":
            # Soft-multiclass: sum_c cw[c] * log(1 + sum_{j!=k} E[log(1+exp(...))])? No, keep pure convex pairwise!
            pass

        # Backprop through m_diff[c, j] = M_sc[c, j] - M_sc[c, k]
        dM = W_m.copy()
        row_sum_m = np.sum(W_m, axis=1)
        dM[np.arange(20), y_of_c] -= row_sum_m
        g_Wp = dM.T @ Mu + reg * Wp
        g_cp = np.sum(dM, axis=0) + reg * cp

        # Backprop through s_cj = sqrt(V[k, j]): d/dV[k, j] = W_s[c, j] / (2 * S_std[k, j])
        A_v = np.zeros((10, 10))
        np.add.at(A_v, y_of_c, W_s)
        # Note V[k, j] = ||Wp[j] - Wp[k]||_{Sigma_W}^2, d(0.5*V)/dWp[a] ...
        # Here dL/dV[k, j] = A_v[k, j] / (2 * S_std[k, j])
        # So dL/dWp[a] = sum_j 2 * (dL/dV[a, j] + dL/dV[j, a]) * Sigma_W (Wp[a] - Wp[j])
        C_v = np.where(S_std > 1e-5, A_v / S_std, 0.0)
        B = C_v + C_v.T
        g_Wp += (np.sum(B, axis=1)[:, None] * WS) - (B @ WS)
        return loss, np.concatenate([g_Wp.ravel(), g_cp])

    res = minimize(og, x0, jac=True, method="L-BFGS-B", options={"gtol": 1e-10, "ftol": 1e-14, "maxiter": 1500})
    Wp = res.x[:190].reshape(10, 19)
    cp = res.x[190:]
    # Normalize scale of (Wp, cp) so ||Wp||_F matches ||W_bar||_F (argmax is scale-invariant, makes comparison crystal clear!)
    Wp -= Wp.mean(axis=0, keepdims=True)
    cp -= cp.mean()
    sc = np.linalg.norm(W_bar) / np.linalg.norm(Wp)
    return Wp * sc, cp * sc, res.success

def solve_chernoff(Mu, Sigma_W, class_weights=None, reg=1e-7):
    cw = (np.ones(20) / 20.0) if class_weights is None else (class_weights / np.sum(class_weights))
    x0 = np.concatenate([W_bar.ravel(), np.zeros(10)])
    def og(x):
        Wp = x[:190].reshape(10, 19); cp = x[190:]
        M_sc = Mu @ Wp.T + cp[None, :]
        WS = Wp @ Sigma_W; Gp = WS @ Wp.T; dp = np.diag(Gp)
        V = dp[:, None] + dp[None, :] - 2.0 * Gp
        F = (M_sc - M_sc[np.arange(20), y_of_c][:, None]) + 0.5 * V[y_of_c, :]
        fm = np.max(F, axis=1, keepdims=True); Ef = np.exp(F - fm); sE = np.sum(Ef, axis=1, keepdims=True)
        loss = np.sum(cw * (fm[:, 0] + np.log(sE[:, 0]))) + 0.5 * reg * (np.sum(Wp**2) + np.sum(cp**2))
        P = (Ef / sE) * cw[:, None]
        dM = P.copy(); dM[np.arange(20), y_of_c] -= cw
        gW = dM.T @ Mu + reg * Wp; gc = np.sum(dM, axis=0) + reg * cp
        Am = np.zeros((10, 10)); np.add.at(Am, y_of_c, P); B = Am + Am.T
        gW += (np.sum(B, axis=1)[:, None] * WS) - (B @ WS)
        return loss, np.concatenate([gW.ravel(), gc])
    res = minimize(og, x0, jac=True, method="L-BFGS-B", options={"gtol": 1e-11, "ftol": 1e-15, "maxiter": 1500})
    Wp = res.x[:190].reshape(10, 19); cp = res.x[190:]
    Wp -= Wp.mean(axis=0, keepdims=True); cp -= cp.mean()
    sc = np.linalg.norm(W_bar) / np.linalg.norm(Wp)
    return Wp * sc, cp * sc, res.success

def build_with_diff_bias(Wp, cp, S0_mat):
    """Apply exact gauge-invariant differential bias preserving original empirical calibration."""
    b20_m = -0.5 * np.diag(W20 @ S0_mat @ W20.T); b20_m -= b20_m.mean()
    A = Wp @ Pinv
    # Wait: what is the right scale of Wp relative to W20?!
    # IMPORTANT CHECK!! In Wp = sc * Wp_raw, cp = sc * cp_raw!
    # Wait: if we rescale Wp by `sc`, then `A = Wp @ Pinv` ALSO scales by `sc`, AND `cp` ALSO scales by `sc`!
    # So `b_diff = cp + A @ (b20_orig - b20_m)` ALSO scales by `sc`!
    # THEREFORE, RESCALING (Wp, cp) BY ANY POSITIVE CONSTANT `sc` RESCALES (Wp, b_diff) BY THE EXACT SAME `sc`
    # AND LEAVES THE DECISION BOUNDARY 100.000% INVARIANT!!
    # Let's double check that!
    #   (sc*Wp) @ h + (sc*cp + sc*A @ (b20_orig - b20_m)) = sc * [Wp @ h + cp + A @ (b20_orig - b20_m)]!
    # YES!! 100.000% SCALE-INVARIANT!!
    b_diff = cp + A @ (b20_orig - b20_m)
    b_diff -= b_diff.mean()
    delta_b = cp - A @ b20_m
    delta_b -= delta_b.mean()
    return Wp, b_diff, delta_b, A

# Compare GH-Logistic vs Chernoff vs Pooled LDA on M=cs, snr_m=2.5!
Mu_cs = W20 @ S0_cs
SW_cs = S0_cs / 2.5

W_gh, b_gh_m, ok_gh = solve_gh_logistic(Mu_cs, SW_cs)
W_ch, b_ch_m, ok_ch = solve_chernoff(Mu_cs, SW_cs)
K_lda = (10.0 / 2.5) * np.eye(10) + D_19 @ S0_cs @ D_19.T
W_lda = W_bar - (W_bar @ S0_cs @ D_19.T) @ np.linalg.solve(K_lda, D_19)
b_lda_m = -0.5 * np.sum((W_bar @ S0_cs) * W_lda, axis=1); b_lda_m -= b_lda_m.mean()
sc_l = np.linalg.norm(W_bar) / np.linalg.norm(W_lda)
W_lda *= sc_l; b_lda_m *= sc_l

_, b_gh_d, db_gh, A_gh = build_with_diff_bias(W_gh, b_gh_m, S0_cs)
_, b_ch_d, db_ch, A_ch = build_with_diff_bias(W_ch, b_ch_m, S0_cs)
_, b_lda_d, db_lda, A_lda = build_with_diff_bias(W_lda, b_lda_m, S0_cs)

print(f"Convergence: GH={ok_gh}, Chernoff={ok_ch}")
print(f"cos(W_gh, W_ch)   = {np.sum(W_gh * W_ch)/(np.linalg.norm(W_gh)*np.linalg.norm(W_ch)):.5f}")
print(f"cos(W_gh, W_lda)  = {np.sum(W_gh * W_lda)/(np.linalg.norm(W_gh)*np.linalg.norm(W_lda)):.5f}")
print(f"cos(W_ch, W_lda)  = {np.sum(W_ch * W_lda)/(np.linalg.norm(W_ch)*np.linalg.norm(W_lda)):.5f}")
print(f"corr(db_gh, db_ch)= {np.corrcoef(db_gh, db_ch)[0,1]:.5f}, max|db_gh - db_ch|={np.max(np.abs(db_gh - db_ch)):.4f}")
print("\nPer-pair delta_b comparison (normalized to ||W|| = ||W_bar||):")
for k, (r, t) in enumerate(redirect):
    print(f"  k={k} ({r:2d}->{t:2d}): db_gh={db_gh[k]:+.3f}, db_ch={db_ch[k]:+.3f}, db_lda={db_lda[k]:+.3f} | "
          f"row_cos(gh,ch)={np.dot(W_gh[k],W_ch[k])/(np.linalg.norm(W_gh[k])*np.linalg.norm(W_ch[k])):.4f}")

# Build realistic calibrated Shift scenarios (all calibrated to original fc2_w!) and evaluate GH vs Chernoff vs LDA vs T-tilted!
def eval_exact(Wp, cp, Mu, Sigma_W):
    M_sc = Mu @ Wp.T + cp[None, :]
    WS = Wp @ Sigma_W; Gp = WS @ Wp.T; dp = np.diag(Gp)
    V = np.maximum(dp[:, None] + dp[None, :] - 2.0 * Gp, 1e-12)
    acc = np.zeros(20)
    for c in range(20):
        k = y_of_c[c]
        zs = [(M_sc[c, k] - M_sc[c, j]) / np.sqrt(V[k, j]) for j in range(10) if j != k]
        acc[c] = np.prod(norm.cdf(zs))
    return acc[is_R].mean() * 100, acc[~is_R].mean() * 100

def make_shift_scenario(S0_mat, snr_m, sig_scale=1.0, flat_pow=1.0):
    b20_m = -0.5 * np.diag(W20 @ S0_mat @ W20.T); b20_m -= b20_m.mean()
    dh = Pinv @ (-(b20_orig - b20_m))
    Mu_raw = W20 @ S0_mat
    if flat_pow != 1.0:
        Um, sm, Vtm = np.linalg.svd(Mu_raw, full_matrices=False)
        sm_f = (sm ** flat_pow) * (np.linalg.norm(sm) / np.linalg.norm(sm ** flat_pow))
        Mu_raw = (Um * sm_f[None, :]) @ Vtm
    Mu = sig_scale * Mu_raw + dh[None, :]
    SW = (sig_scale ** 2) * S0_mat / snr_m
    return Mu, SW

scens = [
    ("CS_m1.5",  *make_shift_scenario(S0_cs, 1.5)),
    ("CS_m2.5",  *make_shift_scenario(S0_cs, 2.5)),
    ("CS_m4.0",  *make_shift_scenario(S0_cs, 4.0)),
    ("I_m2.0",   *make_shift_scenario(S0_I, 2.0)),
    ("Half_m2.5",*make_shift_scenario(S0_half, 2.5)),
    ("Shr0.7",   *make_shift_scenario(S0_cs, 2.5, sig_scale=0.7)),
    ("Exp1.3",   *make_shift_scenario(S0_cs, 2.5, sig_scale=1.3)),
    ("Flat0.7",  *make_shift_scenario(S0_cs, 2.5, flat_pow=0.7)),
]

# Oracle for each scenario = GH-Logistic solved on THAT scenario!
orac = {}
for sname, Mu, SW in scens:
    Wo, bo, _ = solve_gh_logistic(Mu, SW)
    orac[sname] = eval_exact(Wo, bo, Mu, SW)

# Test candidates including T-tilted weights!
b_bar_orig = np.array([0.5*(b20_orig[r]+b20_orig[t]) for r,t in redirect]); b_bar_orig -= b_bar_orig.mean()
test_cands = [
    ("Naive_Wbar (orig b)", W_bar, b_bar_orig),
    ("LDA_cs_m2.5_diff",    W_lda, b_lda_d),
    ("Chern_cs_m2.5_diff",  W_ch,  b_ch_d),
    ("GH_cs_m2.5_diff",     W_gh,  b_gh_d),
]
for tilt_T in [1.1, 1.25, 1.5]:
    cw = np.where(is_R, 1.0, tilt_T)
    Wt, bt_m, _ = solve_gh_logistic(Mu_cs, SW_cs, class_weights=cw)
    _, bt_d, _, _ = build_with_diff_bias(Wt, bt_m, S0_cs)
    test_cands.append((f"GH_cs_tiltT={tilt_T:.2f}", Wt, bt_d))

# Also test GH on M=I and M=half and snr_m=2.0, 3.0!
for mname, S0m in [("I", S0_I), ("half", S0_half)]:
    Wm, bm_m, _ = solve_gh_logistic(W20 @ S0m, S0m / 2.5)
    _, bm_d, _, _ = build_with_diff_bias(Wm, bm_m, S0m)
    test_cands.append((f"GH_{mname}_m2.5_diff", Wm, bm_d))

print("\n=== REGRET vs Scenario-Matched GH-Logistic Oracle (dR / dT in pct pts) across 8 Calibrated Scenarios ===")
hdr = f"{'Candidate':20s} | " + " | ".join(f"{s[0]:9s}" for s in scens) + " | minR  minT"
print(hdr)
print("-" * len(hdr))
for cname, Wc, bc in test_cands:
    cells = []
    mr, mt = 1e9, 1e9
    for sname, Mu, SW in scens:
        rc, tc = eval_exact(Wc, bc, Mu, SW)
        ro, to = orac[sname]
        dr, dt = rc - ro, tc - to
        mr = min(mr, dr); mt = min(mt, dt)
        cells.append(f"{dr:+4.1f}/{dt:+4.1f}")
    print(f"{cname:20s} | " + " | ".join(f"{c:9s}" for c in cells) + f" | {mr:+5.1f} {mt:+5.1f}")
