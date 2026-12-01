# WHY: Map the 6 blocks of W1, inspect W2 structure, validate exact ReLU covariance quadrature, and compare actual v2 with block-diagonal v2(S0).
import numpy as np
from scipy.stats import norm
from scipy.integrate import quad

W1, b1, m1, v1, g1, be1 = W["W1"], W["b1"], W["m1"], W["v1"], W["g1"], W["be1"]
W2, b2, m2, v2, g2, be2 = W["W2"], W["b2"], W["m2"], W["v2"], W["g2"], W["be2"]

# 1. Exact block structure of W1
nz_mask = np.abs(W1) > 1e-12
# Group input columns by which rows touch them
col_groups = []
seen_cols = set()
for c in range(12):
    if c in seen_cols:
        continue
    rows = set(np.where(nz_mask[:, c])[0])
    cols = {c}
    changed = True
    while changed:
        changed = False
        new_cols = set(np.where(nz_mask[list(rows), :].any(axis=0))[0])
        if new_cols - cols:
            cols |= new_cols
            changed = True
        new_rows = set(np.where(nz_mask[:, list(cols)].any(axis=1))[0])
        if new_rows - rows:
            rows |= new_rows
            changed = True
    seen_cols |= cols
    col_groups.append((sorted(cols), sorted(rows)))

print("Exact block partition of W1 (input cols -> hidden rows):")
for b_idx, (cols, rows) in enumerate(col_groups):
    print(f"  Block {b_idx}: cols={cols} (dim={len(cols)}), n_rows={len(rows)}, rows={rows}")

# 2. Recover exact diagonal blocks of Sigma from v1
Sigma_diag = np.zeros((12, 12))
for b_idx, (cols, rows) in enumerate(col_groups):
    Wb = W1[np.ix_(rows, cols)]
    vb = v1[rows]
    db = len(cols)
    ii, jj = np.triu_indices(db)
    Ab = np.zeros((len(rows), len(ii)))
    for r in range(len(rows)):
        w = Wb[r]
        vals = w[ii] * w[jj]
        vals[ii != jj] *= 2.0
        Ab[r] = vals
    xb, _, rk, sv = np.linalg.lstsq(Ab, vb, rcond=None)
    res = np.max(np.abs(Ab @ xb - vb))
    Sb = np.zeros((db, db))
    Sb[ii, jj] = xb
    Sb[jj, ii] = xb
    Sigma_diag[np.ix_(cols, cols)] = Sb
    print(f"  Block {b_idx}: rank(Ab)={rk}/{len(ii)}, max_res={res:.2e}, eigvals={np.round(np.linalg.eigvalsh(Sb), 5)}")

# Check W2 sparsity/structure
print("\nW2 entries < 1e-10:", np.sum(np.abs(W2) < 1e-10), "out of", W2.size)
# Check block norms of W2 columns grouped by hidden blocks
print("W2 column block Frobenius norms:")
for b_idx, (cols, rows) in enumerate(col_groups):
    print(f"  Block {b_idx} (n_rows={len(rows)}): ||W2[:, rows]||_F = {np.linalg.norm(W2[:, rows]):.4f}")

# 3. Validate exact vectorized Gauss-Legendre ReLU covariance G(t1, t2, rho)
# Using 64-point GL quadrature on [0, arcsin(rho)]
GL_X, GL_W = np.polynomial.legendre.leggauss(64)

def relu_cov_and_deriv(t, R):
    """
    t: (H,) thresholds be1 / g1 (assuming g1 > 0)
    R: (H, H) correlation matrix with entries in [-1, 1]
    Returns G (H, H) = Cov(relu(Z_i + t_i), relu(Z_j + t_j))
    and dG (H, H) = dG / dR_ij = Phi_2(t_i, t_j; R_ij)
    """
    R_clip = np.clip(R, -1.0, 1.0)
    Phi_t = norm.cdf(t)
    phi_t = norm.pdf(t)
    t1 = t[:, None]
    t2 = t[None, :]
    
    # theta in [0, arcsin(R)] via u = (GL_X + 1) / 2 in [0, 1]
    u = 0.5 * (GL_X + 1.0) # (Q,)
    w = 0.5 * GL_W         # (Q,)
    
    asinR = np.arcsin(R_clip) # (H, H)
    theta = asinR[:, :, None] * u[None, None, :] # (H, H, Q)
    s = np.sin(theta)
    c2 = np.cos(theta)**2
    
    # Stable exponent:
    # if s >= 0: (t1 - t2)^2 / (2 c2) + t1*t2 / (1 + s)
    # if s <  0: (t1 + t2)^2 / (2 c2) - t1*t2 / (1 - s)
    diff2 = (t1 - t2)[:, :, None]**2
    sum2  = (t1 + t2)[:, :, None]**2
    prod  = (t1 * t2)[:, :, None]
    
    # Avoid 0/0 when c2 == 0
    pos = s >= 0.0
    num_pos = np.where(diff2 == 0.0, 0.0, diff2 / np.maximum(2.0 * c2, 1e-300))
    exp_pos = num_pos + prod / (1.0 + np.maximum(s, 0.0))
    num_neg = np.where(sum2 == 0.0, 0.0, sum2 / np.maximum(2.0 * c2, 1e-300))
    exp_neg = num_neg - prod / (1.0 - np.minimum(s, 0.0))
    exponent = np.where(pos, exp_pos, exp_neg)
    
    # exp(-exponent)
    integ = np.exp(-np.clip(exponent, -700.0, 700.0))
    integ = np.where(exponent > 700.0, 0.0, integ)
    
    # dG = Phi(t1)Phi(t2) + (asinR / 2pi) * sum_q w_q * integ
    factor = asinR / (2.0 * np.pi)
    dG = np.outer(Phi_t, Phi_t) + factor * np.einsum('ijq,q->ij', integ, w)
    # G = R*Phi(t1)Phi(t2) + (asinR / 2pi) * sum_q w_q * (R - s) * integ
    G = R_clip * np.outer(Phi_t, Phi_t) + factor * np.einsum('ijq,q->ij', (R_clip[:, :, None] - s) * integ, w)
    
    # Exact diagonal override (exact analytical variance)
    diag_var = t * phi_t + (1.0 + t**2) * Phi_t - (phi_t + t * Phi_t)**2
    np.fill_diagonal(G, diag_var)
    return G, dG

# Cross-check accuracy against adaptive quad on random/extreme (t1, t2, rho)
t_vec = be1 / g1
test_cases = [
    (0.0, 0.0, 0.9999),
    (1.2, 1.21, 0.9999),
    (-1.5, 0.8, -0.999),
    (t_vec[0], t_vec[1], 0.73),
    (t_vec[15], t_vec[44], -1.0),
    (t_vec[15], t_vec[45], 1.0),
]
max_err_G = 0.0
max_err_dG = 0.0
for a, b, rho in test_cases:
    tt = np.array([a, b])
    RR = np.array([[1.0, rho], [rho, 1.0]])
    G_gl, dG_gl = relu_cov_and_deriv(tt, RR)
    # Adaptive quad reference
    def f_int(th):
        s = np.sin(th)
        c2 = np.cos(th)**2
        if c2 < 1e-30:
            return 0.0
        ex = (a*a - 2*a*b*s + b*b) / (2.0 * c2)
        return 0.0 if ex > 700 else np.exp(-ex)
    ref_dG = norm.cdf(a)*norm.cdf(b) + quad(f_int, 0, np.arcsin(rho), epsabs=1e-15, epsrel=1e-13, limit=200)[0] / (2*np.pi)
    ref_G = rho*norm.cdf(a)*norm.cdf(b) + quad(lambda th: (rho - np.sin(th))*f_int(th), 0, np.arcsin(rho), epsabs=1e-15, epsrel=1e-13, limit=200)[0] / (2*np.pi)
    max_err_G = max(max_err_G, abs(G_gl[0,1] - ref_G))
    max_err_dG = max(max_err_dG, abs(dG_gl[0,1] - ref_dG))
    print(f"  test ({a:.2f}, {b:.2f}, {rho:.4f}): err_G={abs(G_gl[0,1]-ref_G):.2e}, err_dG={abs(dG_gl[0,1]-ref_dG):.2e}")

# 4. Compute v2 predicted by block-diagonal Sigma_diag and compare with actual v2!
inv_sqrt_v1 = 1.0 / np.sqrt(v1)
R0 = (W1 @ Sigma_diag @ W1.T) * np.outer(inv_sqrt_v1, inv_sqrt_v1)
G0, _ = relu_cov_and_deriv(t_vec, R0)
Ch0 = G0 * np.outer(g1, g1)
v2_0 = np.einsum('ji,ik,jk->j', W2, Ch0, W2)
diff_v2 = v2 - v2_0
print(f"\nv2 vs block-diagonal v2(Sigma_diag):")
print(f"  ||v2|| = {np.linalg.norm(v2):.6f}, ||v2_0|| = {np.linalg.norm(v2_0):.6f}")
print(f"  ||v2 - v2_0|| = {np.linalg.norm(diff_v2):.6f}, rel diff = {np.linalg.norm(diff_v2)/np.linalg.norm(v2):.6f}")
print(f"  max |v2 - v2_0| = {np.max(np.abs(diff_v2)):.6f}, min/max(v2 - v2_0) = {diff_v2.min():.6f}, {diff_v2.max():.6f}")

# Also check what rank-12 error we WOULD get if Sigma were Sigma_diag!
d2 = g2 / np.sqrt(v2)
M0 = (d2[:, None] * W2) @ Ch0 @ (d2[:, None] * W2).T
ev0 = np.linalg.eigvalsh(M0)[::-1]
print(f"\nIf Sigma were block-diagonal Sigma_diag:")
print(f"  trace(M0) = {ev0.sum():.6f} vs ||g2||^2 = {np.sum(g2**2):.6f}")
print(f"  tail sum (k>=12) / ||g2||^2 = {ev0[12:].sum() / np.sum(g2**2):.6f} (gate = {W['gate'][0]:.5f})")
print(f"  top 20 eigvals of M0:", np.round(ev0[:20], 4))
