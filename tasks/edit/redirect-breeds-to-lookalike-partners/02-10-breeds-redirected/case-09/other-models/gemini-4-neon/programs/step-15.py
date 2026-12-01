# WHY: Check delta_h plausibility, compare direct fc2_wc vs ones_u-stripped formulations, inspect sensitivity of Chernoff-MGF and Pooled LDA to snr_m and metric, and compare scale-equivariant vs constant bias implementations.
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
H_SCALE = 7.459  # mean(ones_u . h) on pass_1 structured probes

# 1. Check delta_h plausibility!
U2, s2, Vt2 = np.linalg.svd(fc2_wc, full_matrices=False)
V19_full = Vt2[:19]  # (19, 128) full rowspace of fc2_wc
W20_full = fc2_wc @ V19_full.T  # (20, 19)
P_row = V19_full.T @ V19_full
P_perp = np.eye(128) - P_row

# Compare embedded bias using FULL fc2_wc vs W_orth
q_cs_full = -0.5 * np.einsum('ij,jk,ik->i', fc2_wc, M_cs, fc2_wc)
b20_orig = (fc2_wc @ ones_u) * H_SCALE + fc2_bc
b20_orig -= b20_orig.mean()
sc_cs_full = np.cov(q_cs_full, b20_orig)[0, 1] / np.var(q_cs_full)
b20_model_full = sc_cs_full * (q_cs_full - q_cs_full.mean())
resid_full = b20_orig - b20_model_full

# Implied delta_h in R^128 (minimum norm in rowspan(fc2_wc)) such that fc2_wc @ delta_h = -resid_full
delta_h = np.linalg.pinv(fc2_wc) @ (-resid_full)
h_bar_implied = H_SCALE * ones_u + delta_h
d1 = np.load("/work/pass_1.npz")
h_bar_p1 = d1["source__fc1"][3:14].mean(axis=0)

print("=== Plausibility check of implied h_bar_true = 7.459*ones_u + delta_h ===")
print(f"  ||7.459*ones_u|| = {H_SCALE:.3f}, ||delta_h|| = {np.linalg.norm(delta_h):.3f} (ratio = {np.linalg.norm(delta_h)/H_SCALE:.3f})")
print(f"  h_bar_implied: min={h_bar_implied.min():+.3f}, mean={h_bar_implied.mean():+.3f}, max={h_bar_implied.max():+.3f}, frac>0={(h_bar_implied>0).mean():.3f}")
print(f"  cos(delta_h, h_bar_p1 - (h_bar_p1.ones_u)*ones_u) = {np.dot(delta_h, h_bar_p1 - np.dot(h_bar_p1, ones_u)*ones_u)/(np.linalg.norm(delta_h)*np.linalg.norm(h_bar_p1 - np.dot(h_bar_p1, ones_u)*ones_u)):+.4f}")
print(f"  cos(delta_h, fc1_b) = {np.dot(delta_h, fc1_b)/(np.linalg.norm(delta_h)*np.linalg.norm(fc1_b)):+.4f}")
print(f"  Pairwise correlation of resid_full[r] vs resid_full[t]: r = {np.corrcoef([resid_full[r] for r,t in redirect], [resid_full[t] for r,t in redirect])[0,1]:+.4f}")

# 2. Check P_perp(ones_u) entry distribution and exact scaling!
u_perp_raw = P_perp @ ones_u
u_perp = u_perp_raw / np.linalg.norm(u_perp_raw)
print("\n=== Geometry of u_perp = P_perp(ones_u) / ||P_perp(ones_u)|| ===")
print(f"  ||P_perp(ones_u)|| = {np.linalg.norm(u_perp_raw):.4f}")
print(f"  u_perp entries: min={u_perp.min():+.4f}, med={np.median(u_perp):+.4f}, max={u_perp.max():+.4f}, pos_frac={(u_perp>0).mean():.3f}")
print(f"  On pass_1 structured probes: mean(ones_u.h)={np.mean(d1['source__fc1'][3:14]@ones_u):.3f}, mean(u_perp.h)={np.mean(d1['source__fc1'][3:14]@u_perp):.3f}, ratio={np.mean(d1['source__fc1'][3:14]@u_perp)/np.mean(d1['source__fc1'][3:14]@ones_u):.4f}")
# Notice: u_perp . ones_u = ||P_perp(ones_u)|| = 0.8505! And empirical ratio is 5.893/7.459 = 0.7901!
# Wait: what is u_perp . h_bar_implied?!
# Since delta_h is in rowspan(fc2_wc) and u_perp is in P_perp, u_perp . delta_h == 0!!
# So u_perp . h_bar_implied == 7.459 * ||P_perp(ones_u)|| == 6.344!!
print(f"  Exact u_perp . h_bar_implied = {np.dot(u_perp, h_bar_implied):.3f} (= H_SCALE * ||P_perp(ones_u)|| = {H_SCALE * np.linalg.norm(u_perp_raw):.3f})")

# 3. Now compare FULL fc2_wc vs ones_u-stripped W_orth in Chernoff-MGF and Pooled LDA!
#    Also sweep snr_m in [1.0, 1.5, 2.0, 2.5, 3.5, 5.0] and inspect how stable (A, delta_b) are!
def solve_chernoff_direct(W_128, M_128, snr_m=2.5):
    """Solve Chernoff-MGF directly in the 19D rowspace of W_128, returning (W_new_128, A_10x20, delta_b_logits, delta_beta_ones)."""
    U, s, Vt = np.linalg.svd(W_128, full_matrices=False)
    V = Vt[:19]
    W20 = W_128 @ V.T  # (20, 19)
    Pinv = np.linalg.pinv(W20)
    # Calibrate kappa_M purely from weights! (NO H_SCALE needed for kappa_M!)
    # Wait: (fc2_wc @ ones_u) ~ kappa_M * (-0.5 * diag(W_128 @ M_128 @ W_128.T))
    q_raw = -0.5 * np.einsum('ij,jk,ik->i', W_128, M_128, W_128)
    kappa_M = np.cov(q_raw, fc2_wc @ ones_u)[0, 1] / np.var(q_raw)  # pure weight-only!
    S0_19 = (kappa_M * H_SCALE) * (V @ M_128 @ V.T)
    Sigma_W = S0_19 / snr_m
    Mu = W20 @ S0_19
    b20_model = -0.5 * np.diag(W20 @ S0_19 @ W20.T)
    b20_model -= b20_model.mean()

    W_bar = np.array([0.5*(W20[r]+W20[t]) for r,t in redirect])
    x0 = np.concatenate([(0.5 * snr_m) * W_bar.ravel(), np.zeros(10)])
    reg = 1e-7
    def og(x):
        Wp = x[:190].reshape(10, 19); cp = x[190:]
        M_sc = Mu @ Wp.T + cp[None, :]
        WS = Wp @ Sigma_W; Gp = WS @ Wp.T; dp = np.diag(Gp)
        Vmat = dp[:, None] + dp[None, :] - 2.0 * Gp
        F = (M_sc - M_sc[np.arange(20), y_of_c][:, None]) + 0.5 * Vmat[y_of_c, :]
        fm = np.max(F, axis=1, keepdims=True); Ef = np.exp(F - fm); sE = np.sum(Ef, axis=1, keepdims=True)
        loss = np.mean(fm[:, 0] + np.log(sE[:, 0])) + 0.5 * reg * (np.sum(Wp**2) + np.sum(cp**2))
        P = (Ef / sE) / 20.0
        dM = P.copy(); dM[np.arange(20), y_of_c] -= 1.0 / 20.0
        gW = dM.T @ Mu + reg * Wp; gc = np.sum(dM, axis=0) + reg * cp
        Am = np.zeros((10, 10)); np.add.at(Am, y_of_c, P); B = Am + Am.T
        gW += (np.sum(B, axis=1)[:, None] * WS) - (B @ WS)
        return loss, np.concatenate([gW.ravel(), gc])
    res = minimize(og, x0, jac=True, method="L-BFGS-B", options={"gtol": 1e-11, "ftol": 1e-15, "maxiter": 1500})
    Wp = (2.0 / snr_m) * (res.x[:190].reshape(10, 19))
    cp = (2.0 / snr_m) * (res.x[190:])
    Wp -= Wp.mean(axis=0, keepdims=True)
    cp -= cp.mean()
    A = Wp @ Pinv
    # Center rows of A so mean(A[k]) = 0 (purely for readability; A @ W20 and A @ b20_model are invariant!)
    A_c = A - A.mean(axis=1, keepdims=True)
    # Differential bias delta_b = cp - A @ b20_model (in logits!)
    delta_b = cp - A @ b20_model
    delta_b -= delta_b.mean()
    # Notice: delta_b / H_SCALE is PURELY WEIGHT-ONLY (independent of H_SCALE!! Check!)
    delta_beta = delta_b / H_SCALE
    W_128_out = Wp @ V
    return W_128_out, A_c, delta_b, delta_beta, kappa_M

print("\n=== Compare Direct fc2_wc vs ones_u-stripped W_orth (M=cs, snr_m=2.5) ===")
W_orth = fc2_wc - np.outer(fc2_wc @ ones_u, ones_u)
Wd_full, Ad_full, db_full, dbeta_full, k_full = solve_chernoff_direct(fc2_wc, M_cs, 2.5)
Wd_orth, Ad_orth, db_orth, dbeta_orth, k_orth = solve_chernoff_direct(W_orth, M_cs, 2.5)
# Compare cosines of Wd_full vs (Ad_orth @ fc2_wc) (after adding back inherited ones_u component!)
W_rebuilt_from_orth = Ad_orth @ fc2_wc
cos_rows = [np.dot(Wd_full[k], W_rebuilt_from_orth[k]) / (np.linalg.norm(Wd_full[k])*np.linalg.norm(W_rebuilt_from_orth[k])) for k in range(10)]
print(f"  Row cosines (direct fc2_wc vs orth-rebuilt): min={min(cos_rows):.4f}, mean={np.mean(cos_rows):.4f}")
print(f"  delta_b corr = {np.corrcoef(db_full, db_orth)[0,1]:.4f}, max |diff| = {np.max(np.abs(db_full - db_orth)):.4f}")
for k, (r, t) in enumerate(redirect):
    print(f"  k={k} ({r:2d}->{t:2d}): db_full={db_full[k]:+.3f}, db_orth={db_orth[k]:+.3f} | "
          f"A_full(r,t)=({Ad_full[k,r]:+.3f},{Ad_full[k,t]:+.3f}) vs A_orth=({Ad_orth[k,r]:+.3f},{Ad_orth[k,t]:+.3f})")

print("\n=== Sensitivity of Direct Chernoff (M=cs) across snr_m in [1.0, 1.5, 2.0, 2.5, 3.5, 5.0] ===")
ref_W, ref_A, ref_db, _, _ = solve_chernoff_direct(fc2_wc, M_cs, 2.5)
for m in [1.0, 1.5, 2.0, 2.5, 3.5, 5.0]:
    Wm, Am, dbm, dbetam, _ = solve_chernoff_direct(fc2_wc, M_cs, m)
    # Cosine similarity of full 10x128 weight matrix vs m=2.5
    cos_w = np.sum(Wm * ref_W) / (np.linalg.norm(Wm) * np.linalg.norm(ref_W))
    # Also check norms of rows and delta_b std
    print(f"  snr_m={m:3.1f}: cos(W, W_2.5)={cos_w:.4f}, ||W||_F={np.linalg.norm(Wm):.3f}, "
          f"delta_b std={dbm.std():.3f} [min={dbm.min():+.2f}, max={dbm.max():+.2f}], corr(db, db_2.5)={np.corrcoef(dbm, ref_db)[0,1]:.4f}")

print("\n=== Sensitivity of Direct Chernoff (snr_m=2.5) across Metrics [I, half, cs, fc1] ===")
M_fc1 = fc1_w @ fc1_w.T
for mname, M in [("I", M_I), ("half", M_half), ("cs", M_cs), ("fc1", M_fc1)]:
    Wm, Am, dbm, dbetam, km = solve_chernoff_direct(fc2_wc, M, 2.5)
    cos_w = np.sum(Wm * ref_W) / (np.linalg.norm(Wm) * np.linalg.norm(ref_W))
    print(f"  M={mname:4s} (kappa={km:.3f}): cos(W, W_cs)={cos_w:.4f}, ||W||_F={np.linalg.norm(Wm):.3f}, "
          f"delta_b std={dbm.std():.3f} [min={dbm.min():+.2f}, max={dbm.max():+.2f}], corr(db, db_cs)={np.corrcoef(dbm, ref_db)[0,1]:.4f}")
