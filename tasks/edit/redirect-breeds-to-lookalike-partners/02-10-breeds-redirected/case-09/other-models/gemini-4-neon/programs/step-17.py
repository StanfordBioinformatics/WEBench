# WHY: Construct the non-negative fc2_wc-orthogonal bias direction u_+, inspect per-breed preservation/redirect behavior, and stress-test Chernoff-MGF across snr_m, metric blends, partial-residual calibration, and heteroscedasticity.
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

def cho_saul_cov(C):
    d = np.sqrt(np.maximum(np.diag(C), 1e-12))
    rho = np.clip(C / np.outer(d, d), -1.0, 1.0)
    theta = np.arccos(rho)
    return (np.outer(d, d) / (2.0 * np.pi)) * (np.sin(theta) + (np.pi - theta) * rho - 1.0)

U1, s1, _ = np.linalg.svd(fc1_w, full_matrices=False)
M_I = np.eye(128)
M_half = (U1 * s1[None, :]) @ U1.T
M_cs = cho_saul_cov(fc1_w @ fc1_w.T)
M_fc1 = fc1_w @ fc1_w.T

ones_u = np.ones(128) / np.sqrt(128.0)
H_SCALE = 7.459
b20_orig = (fc2_wc @ ones_u) * H_SCALE + fc2_bc
b20_orig -= b20_orig.mean()

U2, s2, Vt2 = np.linalg.svd(fc2_wc, full_matrices=False)
V19 = Vt2[:19]
W20 = fc2_wc @ V19.T
Pinv = np.linalg.pinv(W20)
P_perp = np.eye(128) - V19.T @ V19
W_bar = np.array([0.5 * (W20[r] + W20[t]) for r, t in redirect])

# 1. Construct exact non-negative u_+ in ker(fc2_wc) closest to ones_u!
#    Minimize 0.5 ||u - ones_u||^2 s.t. V19 @ u == 0, u >= 0 (dual/SLSQP or alternating projection)
#    Even cleaner: dual of min 0.5 ||u - ones_u||^2 s.t. V19 u = 0, u >= 0 is unconstrained convex in lambda in R^19:
#      u(lam) = max(ones_u - V19^T lam, 0)
#      max_lam  -0.5 ||max(ones_u - V19^T lam, 0)||^2 + ... wait: check Lagrangian!
#      L(u, lam) = 0.5 ||u - ones_u||^2 + lam^T V19 u = 0.5 ||u - (ones_u - V19^T lam)||^2 + const(lam)
#      min_{u>=0} L(u, lam) = 0.5 ||min(ones_u - V19^T lam, 0)||^2 + 0.5 ||ones_u||^2 - 0.5 ||ones_u - V19^T lam||^2
#      = -0.5 ||max(ones_u - V19^T lam, 0)||^2 + 0.5 ||ones_u||^2!
#      So minimizing f(lam) = 0.5 ||max(ones_u - V19^T lam, 0)||^2 gives grad f(lam) = -V19 @ max(ones_u - V19^T lam, 0) = 0 => V19 @ u == 0!!
def dual_obj(lam):
    z = ones_u - V19.T @ lam
    u = np.maximum(z, 0.0)
    return 0.5 * np.sum(u**2), -(V19 @ u)

res_u = minimize(dual_obj, V19 @ ones_u, jac=True, method="L-BFGS-B", options={"gtol": 1e-14, "ftol": 1e-15})
u_nn_raw = np.maximum(ones_u - V19.T @ res_u.x, 0.0)
# Normalize so u_nn_scaled . ones_u == 1.0!
u_nn_scaled = u_nn_raw / np.dot(u_nn_raw, ones_u)
u_nn_unit = u_nn_raw / np.linalg.norm(u_nn_raw)

u_perp_raw = P_perp @ ones_u
u_perp_scaled = u_perp_raw / np.dot(u_perp_raw, ones_u)
u_perp_unit = u_perp_raw / np.linalg.norm(u_perp_raw)

print("=== Certified Non-Negative Orthogonal Bias Direction u_+ ===")
print(f"  max |fc2_wc @ u_nn_scaled| = {np.max(np.abs(fc2_wc @ u_nn_scaled)):.3e}")
print(f"  u_nn_scaled: min={u_nn_scaled.min():+.6f}, med={np.median(u_nn_scaled):+.4f}, max={u_nn_scaled.max():+.4f}, frac>0={(u_nn_scaled>0).mean():.3f}")
print(f"  ||u_nn_scaled|| = {np.linalg.norm(u_nn_scaled):.4f} (vs ||u_perp_scaled|| = {np.linalg.norm(u_perp_scaled):.4f})")
print(f"  cos(u_nn, u_perp) = {np.dot(u_nn_unit, u_perp_unit):.6f}, cos(u_nn, ones_u) = {np.dot(u_nn_unit, ones_u):.4f}")

d1 = np.load("/work/pass_1.npz")
h_all = d1["source__fc1"]
h_nat = h_all[3:14]
for name, u_sc in [("ones_u", ones_u), ("u_perp_scaled", u_perp_scaled), ("u_nn_scaled", u_nn_scaled)]:
    p_nat = h_nat @ u_sc
    p_all = h_all @ u_sc
    r_nat = p_nat / np.linalg.norm(h_nat, axis=1)
    r_all = p_all / np.linalg.norm(h_all, axis=1)
    print(f"  {name:14s}: nat mean={p_nat.mean():.3f} (ratio/||h||={r_nat.mean():.3f}, CV={r_nat.std()/r_nat.mean():.3f}) | "
          f"all mean={p_all.mean():.3f} (CV_ratio={r_all.std()/r_all.mean():.3f}, min={p_all.min():.3f})")

# 2. Calibrate S0 for each metric
def calib_S0(M_128):
    q = -0.5 * np.einsum('ij,jk,ik->i', fc2_wc, M_128, fc2_wc)
    kappa = np.cov(q, fc2_wc @ ones_u)[0, 1] / np.var(q)
    return (kappa * H_SCALE) * (V19 @ M_128 @ V19.T), kappa

S0_I, _ = calib_S0(M_I)
S0_half, _ = calib_S0(M_half)
S0_cs, _ = calib_S0(M_cs)
S0_fc1, _ = calib_S0(M_fc1)
S0_blend, _ = calib_S0(0.5 * M_cs / np.trace(V19 @ M_cs @ V19.T) + 0.5 * M_I / 19.0)

def solve_chernoff(Mu, Sigma_W, cw=None, reg=1e-7):
    cw = (np.ones(20)/20.0) if cw is None else (cw / np.sum(cw))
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
    return Wp * sc, cp * sc

def add_diff_bias(Wp, cp, S0_mat, resid_keep=1.0):
    b20_m = -0.5 * np.diag(W20 @ S0_mat @ W20.T); b20_m -= b20_m.mean()
    A = Wp @ Pinv
    b = cp + resid_keep * (A @ (b20_orig - b20_m))
    b -= b.mean()
    return Wp, b

# 3. Stress-test across 10 diverse scenarios INCLUDING:
#    - Calibrated (resid_frac=1.0) on CS (m=1.5, 2.5, 4.0), I (m=2.0), Half (m=2.5), FC1 (m=3.0)
#    - Partial residual (resid_frac=0.5: half real delta_h, half training overfitting!)
#    - Shrinkage 0.7x and Expansion 1.3x
#    - Heteroscedastic: classes with smaller ||w_c|| have 1.5x variance, larger ||w_c|| have 0.7x variance!
def eval_hetero(Wp, cp, Mu, SW_list):
    M_sc = Mu @ Wp.T + cp[None, :]
    acc = np.zeros(20)
    minz = np.zeros(20)
    for c in range(20):
        SW = SW_list[c]
        k = y_of_c[c]
        WS = Wp @ SW; Gp = WS @ Wp.T; dp = np.diag(Gp)
        V = np.maximum(dp[:, None] + dp[None, :] - 2.0 * Gp, 1e-12)
        zs = [(M_sc[c, k] - M_sc[c, j]) / np.sqrt(V[k, j]) for j in range(10) if j != k]
        minz[c] = min(zs)
        acc[c] = np.prod(norm.cdf(zs))
    return acc, minz

def make_scen(S0_mat, snr_m, resid_frac=1.0, sig_scale=1.0, flat_pow=1.0, hetero=False):
    b20_m = -0.5 * np.diag(W20 @ S0_mat @ W20.T); b20_m -= b20_m.mean()
    dh = Pinv @ (-(resid_frac * (b20_orig - b20_m)))
    Mu_raw = W20 @ S0_mat
    if flat_pow != 1.0:
        Um, sm, Vtm = np.linalg.svd(Mu_raw, full_matrices=False)
        sm_f = (sm ** flat_pow) * (np.linalg.norm(sm) / np.linalg.norm(sm ** flat_pow))
        Mu_raw = (Um * sm_f[None, :]) @ Vtm
    Mu = sig_scale * Mu_raw + dh[None, :]
    base_SW = (sig_scale ** 2) * S0_mat / snr_m
    if not hetero:
        SW_list = [base_SW for _ in range(20)]
    else:
        # Variance inversely proportional to ||w_c||^2 (normalized to mean 1)
        inv_n2 = 1.0 / np.sum(W20**2, axis=1)
        inv_n2 /= inv_n2.mean()
        SW_list = [inv_n2[c] * base_SW for c in range(20)]
    return Mu, SW_list

scens = [
    ("CS_m1.5",   *make_scen(S0_cs, 1.5)),
    ("CS_m2.5",   *make_scen(S0_cs, 2.5)),
    ("CS_m4.0",   *make_scen(S0_cs, 4.0)),
    ("I_m2.0",    *make_scen(S0_I, 2.0)),
    ("Half_m2.5", *make_scen(S0_half, 2.5)),
    ("FC1_m3.0",  *make_scen(S0_fc1, 3.0)),
    ("PartRes.5", *make_scen(S0_cs, 2.5, resid_frac=0.5)),
    ("Shr0.7",    *make_scen(S0_cs, 2.5, sig_scale=0.7)),
    ("Flat0.7",   *make_scen(S0_cs, 2.5, flat_pow=0.7)),
    ("Hetero",    *make_scen(S0_cs, 2.5, hetero=True)),
]

# Oracle for each scenario = Chernoff solved on THAT scenario (using mean SW for hetero)
orac = {}
for sname, Mu, SW_list in scens:
    Wo, bo = solve_chernoff(Mu, np.mean(SW_list, axis=0))
    acc_o, _ = eval_hetero(Wo, bo, Mu, SW_list)
    orac[sname] = (acc_o[is_R].mean()*100, acc_o[~is_R].mean()*100, acc_o)

# Build focused finalist candidates!
finalists = []
b_bar_orig = np.array([0.5*(b20_orig[r]+b20_orig[t]) for r,t in redirect]); b_bar_orig -= b_bar_orig.mean()
finalists.append(("Naive_Wbar", W_bar, b_bar_orig))

for mname, S0m in [("cs", S0_cs), ("half", S0_half), ("I", S0_I), ("blend", S0_blend)]:
    for snr_m in [2.0, 2.5, 3.0]:
        if mname in ("half", "I", "blend") and snr_m != 2.5:
            continue
        Wc, bc_m = solve_chernoff(W20 @ S0m, S0m / snr_m)
        Wc, bc_d = add_diff_bias(Wc, bc_m, S0m, resid_keep=1.0)
        finalists.append((f"Ch_{mname}_m{snr_m}_rk1.0", Wc, bc_d))
        if mname == "cs" and snr_m == 2.5:
            _, bc_08 = add_diff_bias(Wc, bc_m, S0m, resid_keep=0.8)
            finalists.append(("Ch_cs_m2.5_rk0.8", Wc, bc_08))
            # Mild tilt T=1.08
            cw = np.where(is_R, 1.0, 1.08)
            Wt, bt_m = solve_chernoff(W20 @ S0m, S0m / snr_m, cw=cw)
            _, bt_d = add_diff_bias(Wt, bt_m, S0m, resid_keep=1.0)
            finalists.append(("Ch_cs_m2.5_tT1.08", Wt, bt_d))

# Also Pooled LDA cs m=2.5
D_19 = np.array([0.5 * (W20[r] - W20[t]) for r, t in redirect])
K_l = (10.0 / 2.5) * np.eye(10) + D_19 @ S0_cs @ D_19.T
W_l = W_bar - (W_bar @ S0_cs @ D_19.T) @ np.linalg.solve(K_l, D_19)
b_l = -0.5 * np.sum((W_bar @ S0_cs) * W_l, axis=1); b_l -= b_l.mean()
sc_l = np.linalg.norm(W_bar) / np.linalg.norm(W_l)
W_l *= sc_l; b_l *= sc_l
W_l, b_ld = add_diff_bias(W_l, b_l, S0_cs, resid_keep=1.0)
finalists.append(("LDA_cs_m2.5_rk1.0", W_l, b_ld))

print("\n=== REGRET vs Scenario-Matched Oracle (dR / dT in pct pts) across 10 Stress Scenarios ===")
hdr = f"{'Candidate':18s} | " + " | ".join(f"{s[0]:9s}" for s in scens) + " | meanR meanT | minR  minT"
print(hdr)
print("-" * len(hdr))
for cname, Wc, bc in finalists:
    cells = []
    drs, dts = [], []
    for sname, Mu, SW_list in scens:
        acc_c, _ = eval_hetero(Wc, bc, Mu, SW_list)
        ro, to, _ = orac[sname]
        dr = acc_c[is_R].mean()*100 - ro
        dt = acc_c[~is_R].mean()*100 - to
        drs.append(dr); dts.append(dt)
        cells.append(f"{dr:+4.1f}/{dt:+4.1f}")
    print(f"{cname:18s} | " + " | ".join(f"{c:9s}" for c in cells) + f" | {np.mean(drs):+5.2f} {np.mean(dts):+5.2f} | {min(drs):+5.1f} {min(dts):+5.1f}")

# Print per-breed breakdown of Ch_cs_m2.5_rk1.0 vs Naive_Wbar on CS_m2.5, I_m2.0, and Hetero!
Wc_best, bc_best = [x[1:] for x in finalists if x[0] == "Ch_cs_m2.5_rk1.0"][0]
print("\n=== Per-breed accuracy (%) of Ch_cs_m2.5_rk1.0 vs Naive_Wbar vs Oracle on CS_m2.5 and Hetero ===")
for sname in ["CS_m2.5", "I_m2.0", "Hetero"]:
    Mu, SW_list = [x[1:] for x in scens if x[0] == sname][0]
    acc_b, _ = eval_hetero(Wc_best, bc_best, Mu, SW_list)
    acc_n, _ = eval_hetero(W_bar, b_bar_orig, Mu, SW_list)
    _, _, acc_o = orac[sname]
    print(f"  Scenario {sname}: Ch(R={acc_b[is_R].mean()*100:.1f}, T={acc_b[~is_R].mean()*100:.1f}) | "
          f"Naive(R={acc_n[is_R].mean()*100:.1f}, T={acc_n[~is_R].mean()*100:.1f}) | "
          f"Oracle(R={acc_o[is_R].mean()*100:.1f}, T={acc_o[~is_R].mean()*100:.1f})")
    worst_t = sorted([c for c in range(20) if not is_R[c]], key=lambda c: acc_b[c] - acc_o[c])[:3]
    worst_r = sorted([c for c in range(20) if is_R[c]], key=lambda c: acc_b[c] - acc_o[c])[:3]
    print("    Worst T diffs (Ch-Or):", ", ".join(f"{c}:{breeds[c][:10]}({(acc_b[c]-acc_o[c])*100:+.1f})" for c in worst_t))
    print("    Worst R diffs (Ch-Or):", ", ".join(f"{c}:{breeds[c][:10]}({(acc_b[c]-acc_o[c])*100:+.1f})" for c in worst_r))
