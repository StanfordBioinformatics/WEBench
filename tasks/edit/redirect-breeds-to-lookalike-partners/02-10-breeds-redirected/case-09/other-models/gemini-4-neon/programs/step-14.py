# WHY: Compute analytical Cho-Saul ReLU covariance of fc1 and stress-test all candidate weight-only designs (measured by regret against the scenario-matched optimal linear head on both R and T) across metric, SNR, residual-bias, shrinkage, and centroid-geometry variations.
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
fc1_b = W["fc1_b"].astype(np.float64)
conv6_w = W["conv6_w"].astype(np.float64)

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
eff_bias_w = fc2_wc @ ones_u  # in weight units (per unit of ones_u . h)
# Recall: on pass_1 structured probes, mean(ones_u . h) = 7.459, and fc2_bc std = 0.071 (tiny)
H_SCALE = 7.459
b20_orig = eff_bias_w * H_SCALE + fc2_bc  # original effective bias in logits
b20_orig -= b20_orig.mean()

U_o, s_o, Vt_o = np.linalg.svd(W_orth, full_matrices=False)
V19 = Vt_o[:19]
W20_19 = W_orth @ V19.T
P_inv = np.linalg.pinv(W20_19)  # (19, 20): A = W_19 @ P_inv satisfies A @ W20_19 = W_19

W_bar_19 = np.array([0.5 * (W20_19[r] + W20_19[t]) for r, t in redirect])
D_19 = np.array([0.5 * (W20_19[r] - W20_19[t]) for r, t in redirect])

# 1. Exact analytical Cho-Saul ReLU-Gaussian covariance from fc1_w (and with conv6 channel norms)
def cho_saul_cov(C):
    d = np.sqrt(np.maximum(np.diag(C), 1e-12))
    rho = np.clip(C / np.outer(d, d), -1.0, 1.0)
    theta = np.arccos(rho)
    # Exact Cov(relu(z_i), relu(z_j)) for zero-mean Gaussian z ~ N(0, C):
    # E[relu(z_i) relu(z_j)] = (d_i d_j / (2 pi)) * (sin theta + (pi - theta) cos theta)
    # E[relu(z_i)] = d_i / sqrt(2 pi) => E[relu(z_i)] E[relu(z_j)] = d_i d_j / (2 pi)
    return (np.outer(d, d) / (2.0 * np.pi)) * (np.sin(theta) + (np.pi - theta) * rho - 1.0)

U1, s1, _ = np.linalg.svd(fc1_w, full_matrices=False)
C_fc1 = fc1_w @ fc1_w.T
c6_var = np.sum(conv6_w.reshape(128, -1)**2, axis=1)
C_fc1_c6 = (fc1_w * c6_var[None, :]) @ fc1_w.T

M_I = np.eye(128)
M_half = (U1 * s1[None, :]) @ U1.T
M_fc1 = C_fc1
M_cs = cho_saul_cov(C_fc1)
M_cs_c6 = cho_saul_cov(C_fc1_c6)
M_reg = 0.4 * C_fc1 + 0.15 * np.eye(128)

print("=== Analytical Cho-Saul covariance check vs embedded quadratic bias & pass_1 spectrum ===")
d1 = np.load("/work/pass_1.npz")
h_nat = d1["source__fc1"][3:14]
hc = h_nat - h_nat.mean(axis=0, keepdims=True)
var_emp_U1 = np.var(hc @ U1, axis=0)

for mname, M in [("I", M_I), ("half", M_half), ("fc1", M_fc1), ("cho_saul", M_cs), ("cs_c6", M_cs_c6), ("reg", M_reg)]:
    q = -0.5 * np.einsum('ij,jk,ik->i', W_orth, M, W_orth)
    r = np.corrcoef(q, b20_orig)[0, 1]
    sc = np.cov(q, b20_orig)[0, 1] / np.var(q)
    # Compare diagonal in U1 basis with empirical var_emp_U1 (log-space correlation across 128 modes)
    diag_U1 = np.einsum('ij,jk,ik->i', U1.T, M, U1.T)
    r_spec = np.corrcoef(np.log(diag_U1 + 1e-8), np.log(var_emp_U1 + 1e-8))[0, 1]
    print(f"  {mname:10s}: r_bias={r:+.4f}, scale={sc:.3f}, r_log_U1_var={r_spec:+.4f}, cond_in_19D={np.linalg.cond(V19 @ M @ V19.T):.2f}")

# Calibrated base Sigma_0 for each metric (in real logit units, matched to b20_orig)
def calib(M):
    q = -0.5 * np.einsum('ij,jk,ik->i', W_orth, M, W_orth)
    sc = np.cov(q, b20_orig)[0, 1] / np.var(q)
    return sc * (V19 @ M @ V19.T)

S0 = {k: calib(M) for k, M in [("I", M_I), ("half", M_half), ("fc1", M_fc1), ("cs", M_cs), ("reg", M_reg)]}

# Helper builders in 19D, returning (W_19, b_total_10, b_model_10) where b_total is in REAL logit units!
# IMPORTANT:
#   For ANY W_19 = A @ W20_19, the original network's inherited bias is (A @ b20_orig),
#   while the model's predicted inherited bias is (A @ b20_model),
#   so the DIFFERENTIAL bias is: b_diff = (A @ b20_orig) + (b_new_model - A @ b20_model)
#                                       = b_new_model + A @ (b20_orig - b20_model)!
def build_lda_caseB(S0_19, snr_m=2.0, bias_mode="diff", damp_mult=1.0):
    """Case B Pooled LDA: Mu = W20 S0, Sigma_W = S0 / snr_m."""
    K = (10.0 / (snr_m * damp_mult)) * np.eye(10) + D_19 @ S0_19 @ D_19.T
    W_lda = W_bar_19 - (W_bar_19 @ S0_19 @ D_19.T) @ np.linalg.solve(K, D_19)
    b_new_model = -0.5 * np.sum((W_bar_19 @ S0_19) * W_lda, axis=1)
    b_new_model -= b_new_model.mean()
    b20_model = -0.5 * np.diag(W20_19 @ S0_19 @ W20_19.T)
    b20_model -= b20_model.mean()
    A = W_lda @ P_inv
    if bias_mode == "model":
        b = b_new_model
    elif bias_mode == "diff":
        b = b_new_model + A @ (b20_orig - b20_model)
    elif bias_mode == "half_resid":
        b = b_new_model + 0.5 * (A @ (b20_orig - b20_model))
    elif bias_mode == "orig_only":
        b = A @ b20_orig
    b -= b.mean()
    return W_lda, b

def build_chernoff_caseB(S0_19, snr_m=2.0, bias_mode="diff", Mu_override=None, b20_override=None):
    """Case B Chernoff-MGF: Mu = W20 S0 (or override), Sigma_W = S0 / snr_m. Returns (W, b) in real logit units."""
    Sigma_W = S0_19 / snr_m
    Mu = (W20_19 @ S0_19) if Mu_override is None else Mu_override
    b20_model = (-0.5 * np.diag(W20_19 @ S0_19 @ W20_19.T)) if b20_override is None else b20_override
    b20_model = b20_model - b20_model.mean()

    x0 = np.concatenate([(0.5 * snr_m) * W_bar_19.ravel(), np.zeros(10)])
    reg = 1e-7
    def obj_grad(x):
        Wp = x[:190].reshape(10, 19)
        cp = x[190:]
        M_sc = Mu @ Wp.T + cp[None, :]
        WS = Wp @ Sigma_W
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
        A_m = np.zeros((10, 10))
        np.add.at(A_m, y_of_c, P)
        B = A_m + A_m.T
        g_Wp += (np.sum(B, axis=1)[:, None] * WS) - (B @ WS)
        return loss, np.concatenate([g_Wp.ravel(), g_cp])
    res = minimize(obj_grad, x0, jac=True, method="L-BFGS-B", options={"gtol": 1e-11, "ftol": 1e-15, "maxiter": 1500})
    Wp = res.x[:190].reshape(10, 19)
    cp = res.x[190:]
    # Scale back by 2 / snr_m so norm matches real logit scale!
    Wp = (2.0 / snr_m) * (Wp - Wp.mean(axis=0, keepdims=True))
    cp = (2.0 / snr_m) * (cp - cp.mean())
    A = Wp @ P_inv
    if bias_mode == "model":
        b = cp
    elif bias_mode == "diff":
        b = cp + A @ (b20_orig - b20_model)
    elif bias_mode == "half_resid":
        b = cp + 0.5 * (A @ (b20_orig - b20_model))
    elif bias_mode == "orig_only":
        b = A @ b20_orig
    b -= b.mean()
    return Wp, b

# Wait: HOW DO WE MODEL A REALISTIC SCENARIO WITH NONZERO RESIDUAL BIAS `resid_c`?!
# Think! Suppose in reality, the 20 original logits z_c(h) on breed c have:
#   z_c = w_c^T h_perp + b20_orig[c]
# If the real network is CALIBRATED for the 20-way task, why did class c have b20_orig[c] = b20_model[c] + resid[c]?
# TWO POSSIBLE PHYSICAL REASONS:
#   Reason 1 (Shifted class-mean norm / offset): class c's mean mu_c is NOT Sigma_0 w_c, instead mu_c = Sigma_0 w_c + delta_mu_c,
#            OR each class c has a different activation norm / scalar offset so that b20_orig[c] IS the exact Bayes bias!
#            Equivalently, if z_20(h) = W20 h + b20_orig is Bayes-optimal for the 20 classes, then under Gaussian h ~ N(mu_c, S_W),
#            Wait: in Gaussian LDA, if W20 = M0 S_W^{-1}, then b20 = -0.5 diag(W20 S_W W20^T) ALWAYS!
#            The ONLY way b20_orig != -0.5 diag(W20 S_W W20^T) for a Bayes-optimal linear classifier is:
#            (a) Different class-conditional scales / non-centered origin: mu_c = h_shift + S_0 w_c!
#                CHECK THAT!! If the true grand mean of h is h_bar_true = h_bar_ones + delta_h (NOT parallel to ones_u!!),
#                then (w_c^T h_bar_true) = (w_c^T h_bar_ones) + (w_c^T delta_h)!!
#                WAIT A SECOND!! STOP EVERYTHING!!
#                CHECK THAT FORMULA!!
#                If h_bar_true = h_bar_ones + delta_h, THEN resid_c = -w_c^T delta_h!!
#                SO Mu_c = delta_h + S_0 w_c!!
#                CHECK WHAT HAPPENS TO A @ Mu_c + b_diff WHEN Mu_c = delta_h + S_0 w_c!!
#                (A @ W20) @ (delta_h + S_0 w_c) + (b_new_model + A @ (-W20 @ delta_h))
#                = A @ W20 @ delta_h + (A W20 S_0 w_c) + b_new_model - A @ W20 @ delta_h
#                = (A W20 S_0 w_c) + b_new_model!!
#                THE UNKNOWN SHIFT delta_h CANCELS OUT 100.000% IDENTICALLY WITH `diff` BIAS,
#                AND DOES **NOT** CANCEL WITH `model` BIAS!!
#            (b) Unequal class variances or unequal ReLU clipping across classes!

# WHOA!! TEST THAT SCENARIO (`Shifted_h_bar`) RIGHT NOW ALONG WITH ALL OTHER SCENARIOS!!
# Specifically, delta_h = pinv(W20_19) @ (-resid_20) gives EXACTLY W20_19 @ delta_h + b20_orig = b20_model!
# So in the `Shifted_h_bar` scenario, the original 20-way classifier (W20_19, b20_orig) IS 100% BAYES OPTIMAL!!

def eval_exact(Wp, cp, Mu, Sigma_W):
    M_sc = Mu @ Wp.T + cp[None, :]
    WS = Wp @ Sigma_W
    Gp = WS @ Wp.T
    dp = np.diag(Gp)
    V = np.maximum(dp[:, None] + dp[None, :] - 2.0 * Gp, 1e-12)
    acc = np.zeros(20)
    for c in range(20):
        k = y_of_c[c]
        zs = [(M_sc[c, k] - M_sc[c, j]) / np.sqrt(V[k, j]) for j in range(10) if j != k]
        acc[c] = np.prod(norm.cdf(zs))
    return acc[is_R].mean() * 100, acc[~is_R].mean() * 100

# Build 9 diverse stress-test scenarios (each has (name, Mu, Sigma_W) AND its own Scenario Oracle Chernoff optimum!)
scenarios = []

# S1: Clean I, m=2.0 (75% 20-way)
scenarios.append(("I_m2", W20_19 @ S0["I"], S0["I"] / 2.0))
# S2: Clean cs (Cho-Saul), m=2.5
scenarios.append(("CS_m2.5", W20_19 @ S0["cs"], S0["cs"] / 2.5))
# S3: Clean half, m=3.0
scenarios.append(("Half_m3", W20_19 @ S0["half"], S0["half"] / 3.0))
# S4: Clean fc1, m=3.5
scenarios.append(("FC1_m3.5", W20_19 @ S0["fc1"], S0["fc1"] / 3.5))
# S5: SHIFTED h_bar (exact calibration of original fc2_w, b20_orig!) with M=cs, m=2.5!
b20_m_cs = -0.5 * np.diag(W20_19 @ S0["cs"] @ W20_19.T); b20_m_cs -= b20_m_cs.mean()
resid_cs = b20_orig - b20_m_cs
delta_h_cs = P_inv @ (-resid_cs)  # so W20_19 @ delta_h_cs = -resid_cs => W20_19 @ (delta_h_cs + S0 w_c) + b20_orig == exact LDA!
scenarios.append(("Shift_CS", (W20_19 @ S0["cs"]) + delta_h_cs[None, :], S0["cs"] / 2.5))
# S6: SHIFTED h_bar with M=I, m=2.0!
b20_m_I = -0.5 * np.diag(W20_19 @ S0["I"] @ W20_19.T); b20_m_I -= b20_m_I.mean()
delta_h_I = P_inv @ (-(b20_orig - b20_m_I))
scenarios.append(("Shift_I", (W20_19 @ S0["I"]) + delta_h_I[None, :], S0["I"] / 2.0))
# S7: TEST SHRINKAGE (0.7x signal relative to h_bar, WITH Shift_CS!)
scenarios.append(("Shr0.7_CS", 0.7 * (W20_19 @ S0["cs"]) + delta_h_cs[None, :], (0.7**2) * S0["cs"] / 2.5))
# S8: TEST EXPANSION (1.3x signal relative to h_bar, WITH Shift_CS!)
scenarios.append(("Exp1.3_CS", 1.3 * (W20_19 @ S0["cs"]) + delta_h_cs[None, :], (1.3**2) * S0["cs"] / 2.5))
# S9: MIXED Centroids (70% Shift_CS + 30% slightly more separated/orthogonalized centroids)
#     Orthogonalized centroids: replace singular values of W20 S0 with power 0.7 (less collapsed!)
Mu_sc = W20_19 @ S0["cs"]
Um, sm, Vtm = np.linalg.svd(Mu_sc, full_matrices=False)
sm_flat = (sm ** 0.7) * (np.linalg.norm(sm) / np.linalg.norm(sm ** 0.7))
Mu_flat = (Um * sm_flat[None, :]) @ Vtm + delta_h_cs[None, :]
scenarios.append(("Flat_CS", Mu_flat, S0["cs"] / 2.5))

# Compute scenario-matched oracle (Chernoff optimum on THAT exact scenario!)
oracles = {}
print("=== Scenario Oracles (matched Chernoff-MGF optimum for each scenario) ===")
for sname, Mu, SW in scenarios:
    # Estimate snr_m = trace(Mu.T Mu) / trace(SW) roughly for optimizer init
    W_or, b_or = build_chernoff_caseB(S0["cs"], snr_m=2.5, bias_mode="model", Mu_override=Mu)
    # Wait: pass actual SW! Let's call a clean direct helper for exact SW:
    def solve_oracle(Mu_s, SW_s):
        x0 = np.concatenate([W_bar_19.ravel(), np.zeros(10)])
        def og(x):
            Wp = x[:190].reshape(10, 19); cp = x[190:]
            M_sc = Mu_s @ Wp.T + cp[None, :]
            WS = Wp @ SW_s; Gp = WS @ Wp.T; dp = np.diag(Gp)
            V = dp[:, None] + dp[None, :] - 2.0 * Gp
            F = (M_sc - M_sc[np.arange(20), y_of_c][:, None]) + 0.5 * V[y_of_c, :]
            fm = np.max(F, axis=1, keepdims=True); Ef = np.exp(F - fm); sE = np.sum(Ef, axis=1, keepdims=True)
            loss = np.mean(fm[:, 0] + np.log(sE[:, 0])) + 0.5e-7 * (np.sum(Wp**2) + np.sum(cp**2))
            P = (Ef / sE) / 20.0
            dM = P.copy(); dM[np.arange(20), y_of_c] -= 1.0 / 20.0
            gW = dM.T @ Mu_s + 1e-7 * Wp; gc = np.sum(dM, axis=0) + 1e-7 * cp
            Am = np.zeros((10, 10)); np.add.at(Am, y_of_c, P); B = Am + Am.T
            gW += (np.sum(B, axis=1)[:, None] * WS) - (B @ WS)
            return loss, np.concatenate([gW.ravel(), gc])
        res = minimize(og, x0, jac=True, method="L-BFGS-B", options={"gtol": 1e-11, "ftol": 1e-15, "maxiter": 1500})
        return res.x[:190].reshape(10, 19), res.x[190:]
    Wo, bo = solve_oracle(Mu, SW)
    r_o, t_o = eval_exact(Wo, bo, Mu, SW)
    oracles[sname] = (r_o, t_o)
    print(f"  {sname:10s}: Oracle R={r_o:5.1f}%, T={t_o:5.1f}%")

# Now build our candidate designs and measure REGRET = (cand - oracle) on R and T across ALL 9 scenarios!
cands = {}
b_bar_orig = np.array([0.5*(b20_orig[r]+b20_orig[t]) for r,t in redirect]); b_bar_orig -= b_bar_orig.mean()
cands["Naive_Wbar (orig b)"] = (W_bar_19, b_bar_orig)
cands["Naive_Wbar (b=0)"]    = (W_bar_19, np.zeros(10))

for mname in ["I", "half", "cs", "reg"]:
    for bmode in ["model", "diff"]:
        cands[f"LDA_{mname}_m2.5_{bmode}"]   = build_lda_caseB(S0[mname], snr_m=2.5, bias_mode=bmode)
        cands[f"Chern_{mname}_m2.5_{bmode}"] = build_chernoff_caseB(S0[mname], snr_m=2.5, bias_mode=bmode)

# Also test half_resid and orig_only on cs!
cands["LDA_cs_m2.5_halfres"]   = build_lda_caseB(S0["cs"], snr_m=2.5, bias_mode="half_resid")
cands["Chern_cs_m2.5_halfres"] = build_chernoff_caseB(S0["cs"], snr_m=2.5, bias_mode="half_resid")
cands["Chern_cs_m2.5_origb"]   = build_chernoff_caseB(S0["cs"], snr_m=2.5, bias_mode="orig_only")

print("\n=== REGRET (Candidate - Oracle) in percentage points: dR / dT across ALL 9 scenarios ===")
hdr = f"{'Candidate':22s} | " + " | ".join(f"{s[0]:9s}" for s in scenarios) + " | minR  minT"
print(hdr)
print("-" * len(hdr))
for cname, (Wc, bc) in cands.items():
    cells = []
    min_r, min_t = 1e9, 1e9
    for sname, Mu, SW in scenarios:
        r_c, t_c = eval_exact(Wc, bc, Mu, SW)
        r_o, t_o = oracles[sname]
        dr, dt = r_c - r_o, t_c - t_o
        min_r = min(min_r, dr); min_t = min(min_t, dt)
        cells.append(f"{dr:+4.1f}/{dt:+4.1f}")
    print(f"{cname:22s} | " + " | ".join(f"{c:9s}" for c in cells) + f" | {min_r:+5.1f} {min_t:+5.1f}")
