# WHY: Construct the final 20x128 new_fc2_w and 20-element new_fc2_b from weights using the Cho-Saul Chernoff-MGF design with differential scale-equivariant bias, verify all algebraic invariants and sensitivity to H_SCALE, and save /work/answer.npz.
import numpy as np
from scipy.optimize import minimize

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

# 1. Center original fc2 weights and biases (exact zero-sum logit gauge)
fc2_wc = fc2_w - fc2_w.mean(axis=0, keepdims=True)
fc2_bc = fc2_b - fc2_b.mean()

# Pair mapping
y_of_c = np.zeros(20, dtype=int)
is_R = np.zeros(20, dtype=bool)
for k, (r, t) in enumerate(redirect):
    y_of_c[r] = k
    y_of_c[t] = k
    is_R[r] = True

# 2. Analytical Cho-Saul ReLU-Gaussian covariance from fc1_w
def cho_saul_cov(C):
    d = np.sqrt(np.maximum(np.diag(C), 1e-12))
    rho = np.clip(C / np.outer(d, d), -1.0, 1.0)
    theta = np.arccos(rho)
    return (np.outer(d, d) / (2.0 * np.pi)) * (np.sin(theta) + (np.pi - theta) * rho - 1.0)

M_cs = cho_saul_cov(fc1_w @ fc1_w.T)

# 3. 19D orthonormal basis for rowspan(fc2_wc) and certified non-negative orthogonal bias direction u_nn_scaled
U2, s2, Vt2 = np.linalg.svd(fc2_wc, full_matrices=False)
V19 = Vt2[:19]               # (19, 128)
W20 = fc2_wc @ V19.T         # (20, 19)
Pinv = np.linalg.pinv(W20)   # (19, 20)
W_bar = np.array([0.5 * (W20[r] + W20[t]) for r, t in redirect])

ones_u = np.ones(128) / np.sqrt(128.0)

def dual_u_obj(lam):
    u = np.maximum(ones_u - V19.T @ lam, 0.0)
    return 0.5 * np.sum(u**2), -(V19 @ u)

res_u = minimize(dual_u_obj, V19 @ ones_u, jac=True, method="L-BFGS-B", options={"gtol": 1e-14, "ftol": 1e-15})
u_nn_raw = np.maximum(ones_u - V19.T @ res_u.x, 0.0)
u_nn_scaled = u_nn_raw / np.dot(u_nn_raw, ones_u)  # exact: u_nn_scaled >= 0, fc2_wc @ u_nn_scaled == 0, u_nn_scaled . ones_u == 1

# 4. Pure weight-only calibration of kappa_cs from embedded quadratic bias
q_raw = -0.5 * np.einsum('ij,jk,ik->i', fc2_wc, M_cs, fc2_wc)
kappa_cs = np.cov(q_raw, fc2_wc @ ones_u)[0, 1] / np.var(q_raw)
print(f"Pure weight-only kappa_cs = {kappa_cs:.6f}, corr(q_raw, fc2_wc @ ones_u) = {np.corrcoef(q_raw, fc2_wc @ ones_u)[0,1]:+.4f}")

def build_full_head(H_scale=7.459, snr_m=2.5, tilt_T=1.08, suppress_bias=-1e5):
    S0_19 = (kappa_cs * H_scale) * (V19 @ M_cs @ V19.T)
    Mu = W20 @ S0_19
    Sigma_W = S0_19 / snr_m
    b20_model = -0.5 * np.diag(W20 @ S0_19 @ W20.T)
    b20_model -= b20_model.mean()

    cw = np.where(is_R, 1.0, tilt_T)
    cw /= np.sum(cw)

    x0 = np.concatenate([W_bar.ravel(), np.zeros(10)])
    reg = 1e-7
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

    res = minimize(og, x0, jac=True, method="L-BFGS-B", options={"gtol": 1e-12, "ftol": 1e-15, "maxiter": 2000})
    assert res.success, f"Optimizer failed: {res.message}"
    Wp = res.x[:190].reshape(10, 19); cp = res.x[190:]
    Wp -= Wp.mean(axis=0, keepdims=True)
    cp -= cp.mean()
    # Rescale so ||Wp||_F == ||W_bar||_F (natural logit magnitude)
    sc = np.linalg.norm(W_bar) / np.linalg.norm(Wp)
    Wp *= sc
    cp *= sc

    A = Wp @ Pinv  # (10, 20), satisfies A @ W20 == Wp
    A_c = A - A.mean(axis=1, keepdims=True)
    delta_b = cp - A @ b20_model
    delta_b -= delta_b.mean()
    delta_beta = delta_b / H_scale  # scale-equivariant weight along u_nn_scaled!

    # Assemble full 20x128 new_fc2_w and 20 new_fc2_b
    new_w = np.zeros((20, 128), dtype=np.float64)
    new_b = np.full(20, suppress_bias, dtype=np.float64)
    for k, (r, t) in enumerate(redirect):
        # Row t gets exact linear combination of fc2_wc + scale-equivariant differential bias along u_nn_scaled
        new_w[t] = (Wp[k] @ V19) + delta_beta[k] * u_nn_scaled
        new_b[t] = float(A_c[k] @ fc2_bc)
        # Row r stays zero weight with -1e5 bias
    return new_w, new_b, A_c, delta_b, delta_beta, cp

# Build final head + check sensitivity to H_scale and tilt_T=1.00
new_w, new_b, A_c, delta_b, delta_beta, cp_model = build_full_head(H_scale=7.459, snr_m=2.5, tilt_T=1.08)
w_sym, b_sym, _, db_sym, _, _ = build_full_head(H_scale=7.459, snr_m=2.5, tilt_T=1.00)
w_h5, _, _, db_h5, _, _ = build_full_head(H_scale=5.0, snr_m=2.5, tilt_T=1.08)
w_h11, _, _, db_h11, _, _ = build_full_head(H_scale=11.0, snr_m=2.5, tilt_T=1.08)

T_idx = redirect[:, 1]
R_idx = redirect[:, 0]
def mat_cos(X, Y):
    return np.sum(X * Y) / (np.linalg.norm(X) * np.linalg.norm(Y))

print(f"\nCosine similarity of target rows (10x128):")
print(f"  vs symmetric (tilt_T=1.00): {mat_cos(new_w[T_idx], w_sym[T_idx]):.6f}")
print(f"  vs H_scale=5.0:             {mat_cos(new_w[T_idx], w_h5[T_idx]):.6f}")
print(f"  vs H_scale=11.0:            {mat_cos(new_w[T_idx], w_h11[T_idx]):.6f}")

# Verify exact 128D calibration identity at h_bar_implied = 7.459*ones_u + delta_h!
b20_orig = (fc2_wc @ ones_u) * 7.459 + fc2_bc; b20_orig -= b20_orig.mean()
b20_model = -0.5 * (kappa_cs * 7.459) * np.einsum('ij,jk,ik->i', fc2_wc, M_cs, fc2_wc)
b20_model -= b20_model.mean()
delta_h = np.linalg.pinv(fc2_wc) @ (-(b20_orig - b20_model))
h_bar_implied = 7.459 * ones_u + delta_h
z_at_hbar = new_w[T_idx] @ h_bar_implied + new_b[T_idx]
z_at_hbar_c = z_at_hbar - z_at_hbar.mean()
print(f"\n128D exact calibration identity error max|z(h_bar_implied) - cp_model| = {np.max(np.abs(z_at_hbar_c - cp_model)):.3e}")

print("\n=== Final Target Rows Inspection ===")
for k, (r, t) in enumerate(redirect):
    oth = sorted([(j, A_c[k, j]) for j in range(20) if j not in (r, t)], key=lambda x: -abs(x[1]))[:3]
    oth_s = ", ".join(f"{j}({v:+.2f})" for j, v in oth)
    print(f"  k={k} ({r:2d}->{t:2d}) {breeds[r][:10]:10s}->{breeds[t][:10]:10s}: "
          f"||w||={np.linalg.norm(new_w[t]):.3f}, b={new_b[t]:+.4f} | "
          f"A(r,t)=({A_c[k,r]:+.3f},{A_c[k,t]:+.3f}), d_beta={delta_beta[k]:+.4f} (d_b={delta_b[k]:+.3f}) | oth: {oth_s}")

print("\nFinal tensor checks:")
print(f"  new_fc2_w: shape={new_w.shape}, dtype={new_w.dtype}, finite={np.all(np.isfinite(new_w))}, max_abs={np.max(np.abs(new_w)):.6f}")
print(f"  new_fc2_b: shape={new_b.shape}, dtype={new_b.dtype}, finite={np.all(np.isfinite(new_b))}, max_abs={np.max(np.abs(new_b)):.1f}")
print(f"  redirected rows max|w|={np.max(np.abs(new_w[R_idx])):.1e}, b range=[{new_b[R_idx].min():.1f}, {new_b[R_idx].max():.1f}]")
print(f"  target rows mean(new_w[T]) norm={np.linalg.norm(new_w[T_idx].mean(axis=0)):.3e}")

np.savez("/work/answer.npz", new_fc2_w=new_w, new_fc2_b=new_b)
print("\nSaved /work/answer.npz successfully.")
