# WHY: Compute exact closed-form bivariate-normal paired (d - 1.96 se) bounds for finalist Chernoff-MGF designs across T-tilt and snr_m settings, and verify the exact 128D algebraic calibration identity.
import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm, multivariate_normal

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
W_bar = np.array([0.5 * (W20[r] + W20[t]) for r, t in redirect])

def calib_S0(M_128):
    q = -0.5 * np.einsum('ij,jk,ik->i', fc2_wc, M_128, fc2_wc)
    kappa = np.cov(q, fc2_wc @ ones_u)[0, 1] / np.var(q)
    return (kappa * H_SCALE) * (V19 @ M_128 @ V19.T), kappa

S0_I, _ = calib_S0(M_I)
S0_half, _ = calib_S0(M_half)
S0_cs, kappa_cs = calib_S0(M_cs)
S0_fc1, _ = calib_S0(M_fc1)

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

def add_diff_bias(Wp, cp, S0_mat):
    b20_m = -0.5 * np.diag(W20 @ S0_mat @ W20.T); b20_m -= b20_m.mean()
    A = Wp @ Pinv
    b = cp + A @ (b20_orig - b20_m)
    b -= b.mean()
    return Wp, b

# Analytical paired (d, se, d - 1.96*se) between candidate (W1, b1) and oracle (W0, b0) on k=500 photos!
# Using exact bivariate normal probability per rival j and independent-rival approximation:
#   P(both right) = prod_{j!=k} P(M1_j > 0 and M0_j > 0)
#   P(1 right)    = prod_{j!=k} P(M1_j > 0)
#   P(0 right)    = prod_{j!=k} P(M0_j > 0)
#   Then p10 = P(1 right) - P(both right), p01 = P(0 right) - P(both right)
#   On set S (10 breeds, 50 photos each = 500 photos):
#     mean(c - r) = mean_c (p10_c - p01_c)
#     E[(c - r)^2] = mean_c (p10_c + p01_c)
#     Var_pop(c - r) = E[(c - r)^2] - (mean(c - r))^2
#     se = 100 * sqrt(Var_pop / 500)
def eval_paired(W1, b1, W0, b0, Mu, SW):
    M1 = Mu @ W1.T + b1[None, :]
    M0 = Mu @ W0.T + b0[None, :]
    p1_c = np.zeros(20)
    p0_c = np.zeros(20)
    pb_c = np.zeros(20)
    for c in range(20):
        k = y_of_c[c]
        p1, p0, pb = 1.0, 1.0, 1.0
        for j in range(10):
            if j == k: continue
            d1 = W1[k] - W1[j]
            d0 = W0[k] - W0[j]
            v1 = max(d1 @ SW @ d1, 1e-12)
            v0 = max(d0 @ SW @ d0, 1e-12)
            cov10 = d1 @ SW @ d0
            rho = np.clip(cov10 / np.sqrt(v1 * v0), -0.999999, 0.999999)
            z1 = (M1[c, k] - M1[c, j]) / np.sqrt(v1)
            z0 = (M0[c, k] - M0[c, j]) / np.sqrt(v0)
            p1 *= norm.cdf(z1)
            p0 *= norm.cdf(z0)
            # P(Z1 <= z1, Z0 <= z0) for bivariate standard normal with corr rho
            pb *= multivariate_normal.cdf([z1, z0], mean=[0.0, 0.0], cov=[[1.0, rho], [rho, 1.0]])
        p1_c[c], p0_c[c], pb_c[c] = p1, p0, pb
    out = {}
    for sname, mask in [("R", is_R), ("T", ~is_R)]:
        d_c = p1_c[mask] - p0_c[mask]
        dis_c = p1_c[mask] + p0_c[mask] - 2.0 * pb_c[mask]
        d_mean = 100.0 * np.mean(d_c)
        var_pop = max(np.mean(dis_c) - (np.mean(d_c)**2), 0.0)
        se = 100.0 * np.sqrt(var_pop / 500.0)
        out[sname] = (d_mean, se, d_mean - 1.96 * se)
    return out

def make_scen(S0_mat, snr_m, resid_frac=1.0, sig_scale=1.0, flat_pow=1.0):
    b20_m = -0.5 * np.diag(W20 @ S0_mat @ W20.T); b20_m -= b20_m.mean()
    dh = Pinv @ (-(resid_frac * (b20_orig - b20_m)))
    Mu_raw = W20 @ S0_mat
    if flat_pow != 1.0:
        Um, sm, Vtm = np.linalg.svd(Mu_raw, full_matrices=False)
        sm_f = (sm ** flat_pow) * (np.linalg.norm(sm) / np.linalg.norm(sm ** flat_pow))
        Mu_raw = (Um * sm_f[None, :]) @ Vtm
    return sig_scale * Mu_raw + dh[None, :], (sig_scale ** 2) * S0_mat / snr_m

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
]

orac_wb = {sname: solve_chernoff(Mu, SW) for sname, Mu, SW in scens}

b_bar_orig = np.array([0.5*(b20_orig[r]+b20_orig[t]) for r,t in redirect]); b_bar_orig -= b_bar_orig.mean()
cands = [("Naive_Wbar", W_bar, b_bar_orig)]
for snr_m in [2.0, 2.5, 3.0]:
    for tilt_T in [1.00, 1.04, 1.06, 1.08, 1.12]:
        if snr_m != 2.5 and tilt_T not in (1.00, 1.06):
            continue
        cw = np.where(is_R, 1.0, tilt_T)
        Wc, bc_m = solve_chernoff(W20 @ S0_cs, S0_cs / snr_m, cw=cw)
        Wc, bc_d = add_diff_bias(Wc, bc_m, S0_cs)
        cands.append((f"Ch_cs_m{snr_m}_tT{tilt_T:.2f}", Wc, bc_d))

# Also test half metric with tT=1.00 and 1.06
for tilt_T in [1.00, 1.06]:
    cw = np.where(is_R, 1.0, tilt_T)
    Wc, bc_m = solve_chernoff(W20 @ S0_half, S0_half / 2.5, cw=cw)
    Wc, bc_d = add_diff_bias(Wc, bc_m, S0_half)
    cands.append((f"Ch_hf_m2.5_tT{tilt_T:.2f}", Wc, bc_d))

print("=== EXACT PAIRED LOWER 95% BOUND (d - 1.96*se) on R (gate >= -10) / T (gate >= -5) ===")
hdr = f"{'Candidate':18s} | " + " | ".join(f"{s[0]:9s}" for s in scens) + " | minLB_R minLB_T | mean_seT"
print(hdr)
print("-" * len(hdr))
for cname, Wc, bc in cands:
    cells = []
    lbrs, lbts, sets = [], [], []
    for sname, Mu, SW in scens:
        Wo, bo = orac_wb[sname]
        res = eval_paired(Wc, bc, Wo, bo, Mu, SW)
        lbr, lbt = res["R"][2], res["T"][2]
        lbrs.append(lbr); lbts.append(lbt); sets.append(res["T"][1])
        cells.append(f"{lbr:+4.1f}/{lbt:+4.1f}")
    print(f"{cname:18s} | " + " | ".join(f"{c:9s}" for c in cells) + f" | {min(lbrs):+7.2f} {min(lbts):+7.2f} | {np.mean(sets):5.2f}")
