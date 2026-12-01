# WHY: Solve v2(Sigma) = v2 over the full open PSD cone with fixed diagonal blocks using the unconstrained 57-parameter block-Cholesky diffeomorphism.
import numpy as np
from scipy.stats import norm
from scipy.optimize import least_squares

W1, b1, m1, v1, g1, be1 = W["W1"], W["b1"], W["m1"], W["v1"], W["g1"], W["be1"]
W2, b2, m2, v2, g2, be2 = W["W2"], W["b2"], W["m2"], W["v2"], W["g2"], W["be2"]

# 1. Reconstruct block partition
nz1 = np.abs(W1) > 1e-12
col_groups = []
seen_cols = set()
for c in range(12):
    if c in seen_cols:
        continue
    rows = set(np.where(nz1[:, c])[0])
    cols = {c}
    while True:
        nc = set(np.where(nz1[list(rows), :].any(axis=0))[0])
        nr = set(np.where(nz1[:, list(cols | nc)].any(axis=1))[0])
        if nc <= cols and nr <= rows:
            break
        cols |= nc
        rows |= nr
    seen_cols |= cols
    col_groups.append((sorted(cols), sorted(rows)))

# Permute input columns so blocks are contiguous!
perm = []
block_slices = []
offset = 0
for cols, _ in col_groups:
    perm.extend(cols)
    block_slices.append(slice(offset, offset + len(cols)))
    offset += len(cols)
perm = np.array(perm)
inv_perm = np.argsort(perm)

W1_p = W1[:, perm]

# Recover exact diagonal blocks in permuted order and build L_blk
Sigma_diag_p = np.zeros((12, 12))
L_blk_p = np.zeros((12, 12))
for b_idx, ((cols, rows), sl) in enumerate(zip(col_groups, block_slices)):
    Wb = W1_p[rows, sl]
    vb = v1[rows]
    db = len(cols)
    ii, jj = np.triu_indices(db)
    Ab = np.zeros((len(rows), len(ii)))
    for r in range(len(rows)):
        w = Wb[r]
        vals = w[ii] * w[jj]
        vals[ii != jj] *= 2.0
        Ab[r] = vals
    xb, _, _, _ = np.linalg.lstsq(Ab, vb, rcond=None)
    Sb = np.zeros((db, db))
    Sb[ii, jj] = xb
    Sb[jj, ii] = xb
    Sigma_diag_p[sl, sl] = Sb
    evals, evecs = np.linalg.eigh(Sb)
    L_blk_p[sl, sl] = evecs @ np.diag(np.sqrt(evals)) @ evecs.T

U_mat = (W1_p @ L_blk_p) / np.sqrt(v1)[:, None] # (48, 12)

# Parameter layout for Y_1, ..., Y_5 (57 unconstrained parameters)
y_specs = []
pos = 0
for a in range(1, len(block_slices)):
    sl = block_slices[a]
    da = sl.stop - sl.start
    ma = sl.start
    y_specs.append((a, sl, da, ma, pos, pos + da * ma))
    pos += da * ma
assert pos == 57

def y_to_L_and_St(y):
    L = np.zeros((12, 12))
    sl0 = block_slices[0]
    L[sl0, sl0] = np.eye(sl0.stop - sl0.start)
    for a, sl, da, ma, p0, p1 in y_specs:
        Ya = y[p0:p1].reshape(da, ma)
        Sa = np.eye(da) + Ya @ Ya.T
        ev, V = np.linalg.eigh(Sa)
        Da = V @ np.diag(1.0 / np.sqrt(ev)) @ V.T
        Ba = Da @ Ya
        L[sl, :ma] = Ba
        L[sl, sl] = Da
    return L, L @ L.T

def y_to_dSt(y):
    """Returns St (12, 12) and dSt_dy (57, 12, 12) exact analytical derivatives."""
    L = np.zeros((12, 12))
    sl0 = block_slices[0]
    L[sl0, sl0] = np.eye(sl0.stop - sl0.start)
    cache = []
    for a, sl, da, ma, p0, p1 in y_specs:
        Ya = y[p0:p1].reshape(da, ma)
        Sa = np.eye(da) + Ya @ Ya.T
        ev, V = np.linalg.eigh(Sa)
        sq = np.sqrt(ev)
        Da = V @ np.diag(1.0 / sq) @ V.T
        Ba = Da @ Ya
        L[sl, :ma] = Ba
        L[sl, sl] = Da
        denom = (sq[:, None] * sq[None, :]) * (sq[:, None] + sq[None, :])
        cache.append((a, sl, da, ma, p0, p1, Ya, V, Da, denom))
    St = L @ L.T
    dSt = np.zeros((57, 12, 12))
    for a, sl, da, ma, p0, p1, Ya, V, Da, denom in cache:
        for idx in range(da * ma):
            r, c = divmod(idx, ma)
            # dYa = E_{r, c}
            # dSa = E_{r, c} Ya^T + Ya E_{c, r}
            dSa = np.zeros((da, da))
            dSa[r, :] += Ya[:, c]
            dSa[:, r] += Ya[:, c]
            dSa_eig = V.T @ dSa @ V
            dDa = -V @ (dSa_eig / denom) @ V.T
            dBa = dDa @ Ya
            dBa[:, c] += Da[:, r]
            # dL only nonzero in rows sl: cols :ma get dBa, cols sl get dDa
            dL_rows = np.zeros((da, 12))
            dL_rows[:, :ma] = dBa
            dL_rows[:, sl] = dDa
            # d(L L^T) = dL L^T + L dL^T
            M = dL_rows @ L.T # (da, 12)
            G_mat = np.zeros((12, 12))
            G_mat[sl, :] += M
            G_mat[:, sl] += M.T
            dSt[p0 + idx] = G_mat
    return St, dSt

# Vectorized ReLU covariance (48-pt GL)
GL_X, GL_W = np.polynomial.legendre.leggauss(48)
GL_U = 0.5 * (GL_X + 1.0)
GL_WT = 0.5 * GL_W

t_vec = be1 / g1
Phi_t = norm.cdf(t_vec)
phi_t = norm.pdf(t_vec)
Phi_outer = np.outer(Phi_t, Phi_t)
t1 = t_vec[:, None]
t2 = t_vec[None, :]
diff2 = (t1 - t2)[:, :, None]**2
sum2  = (t1 + t2)[:, :, None]**2
prod  = (t1 * t2)[:, :, None]
diag_var = t_vec * phi_t + (1.0 + t_vec**2) * Phi_t - (phi_t + t_vec * Phi_t)**2
g1_outer = np.outer(g1, g1)
W2g = W2 * g1[None, :]
B_tensor = W2g[:, :, None] * U_mat[None, :, :] # (96, 48, 12)

def res_and_jac_y(y):
    St, dSt = y_to_dSt(y)
    R = np.clip(U_mat @ St @ U_mat.T, -1.0, 1.0)
    asinR = np.arcsin(R)
    theta_q = asinR[:, :, None] * GL_U[None, None, :]
    s = np.sin(theta_q)
    c2 = np.cos(theta_q)**2
    
    pos = s >= 0.0
    num_pos = np.where(diff2 == 0.0, 0.0, diff2 / np.maximum(2.0 * c2, 1e-300))
    exp_pos = num_pos + prod / (1.0 + np.maximum(s, 0.0))
    num_neg = np.where(sum2 == 0.0, 0.0, sum2 / np.maximum(2.0 * c2, 1e-300))
    exp_neg = num_neg - prod / (1.0 - np.minimum(s, 0.0))
    exponent = np.where(pos, exp_pos, exp_neg)
    
    integ = np.where(exponent > 700.0, 0.0, np.exp(-np.clip(exponent, -700.0, 700.0)))
    factor = asinR / (2.0 * np.pi)
    
    dG = Phi_outer + factor * np.einsum('ijq,q->ij', integ, GL_WT)
    G  = R * Phi_outer + factor * np.einsum('ijq,q->ij', (R[:, :, None] - s) * integ, GL_WT)
    np.fill_diagonal(G, diag_var)
    
    Ch = G * g1_outer
    v2_pred = np.einsum('ji,ik,jk->j', W2, Ch, W2)
    
    tmp = np.einsum('jip,ik->jkp', B_tensor, dG)
    K = np.einsum('jkp,jkq->jpq', tmp, B_tensor) # (96, 12, 12)
    # dv2_j / dy_m = sum_{p,q} K[j,p,q] * dSt[m,p,q]
    J = np.einsum('jpq,mpq->jm', K, dSt)
    return v2_pred - v2, J

def res_only(y):
    St, _ = y_to_L_and_St(y)
    R = np.clip(U_mat @ St @ U_mat.T, -1.0, 1.0)
    asinR = np.arcsin(R)
    theta_q = asinR[:, :, None] * GL_U[None, None, :]
    s = np.sin(theta_q)
    c2 = np.cos(theta_q)**2
    pos = s >= 0.0
    num_pos = np.where(diff2 == 0.0, 0.0, diff2 / np.maximum(2.0 * c2, 1e-300))
    exp_pos = num_pos + prod / (1.0 + np.maximum(s, 0.0))
    num_neg = np.where(sum2 == 0.0, 0.0, sum2 / np.maximum(2.0 * c2, 1e-300))
    exp_neg = num_neg - prod / (1.0 - np.minimum(s, 0.0))
    exponent = np.where(pos, exp_pos, exp_neg)
    integ = np.where(exponent > 700.0, 0.0, np.exp(-np.clip(exponent, -700.0, 700.0)))
    factor = asinR / (2.0 * np.pi)
    G = R * Phi_outer + factor * np.einsum('ijq,q->ij', (R[:, :, None] - s) * integ, GL_WT)
    np.fill_diagonal(G, diag_var)
    Ch = G * g1_outer
    return np.einsum('ji,ik,jk->j', W2, Ch, W2) - v2

# Verify exact Jacobian at a random y
rng = np.random.default_rng(0)
y_test = rng.normal(0, 0.3, size=57)
r0, J0 = res_and_jac_y(y_test)
eps = 1e-7
for idx in [0, 10, 35, 56]:
    yp = y_test.copy(); yp[idx] += eps
    ym = y_test.copy(); ym[idx] -= eps
    fd = (res_only(yp) - res_only(ym)) / (2 * eps)
    print(f"FD check idx={idx}: max |J - fd| = {np.max(np.abs(J0[:, idx] - fd)):.2e}")

# Solve from y = 0 using least_squares (LM and TRF)
def fun(y):
    return res_only(y)

def jac(y):
    _, J = res_and_jac_y(y)
    return J

print("\nRunning least_squares (method='lm') from y=0...")
sol = least_squares(fun, np.zeros(57), jac=jac, method='lm', xtol=1e-14, ftol=1e-14, gtol=1e-14, max_nfev=300)
print("Success:", sol.success, "status:", sol.status, "message:", sol.message)
print("nfev:", sol.nfev, "||res||:", np.linalg.norm(sol.fun), "max_rel:", np.max(np.abs(sol.fun) / v2))
print("max |y|:", np.max(np.abs(sol.x)))

_, St_p = y_to_L_and_St(sol.x)
Sigma_p = L_blk_p @ St_p @ L_blk_p.T
Sigma_orig = Sigma_p[np.ix_(inv_perm, inv_perm)]
print("Eigenvalues of St_sol:", np.linalg.eigvalsh(St_p))
print("Eigenvalues of Sigma_sol:", np.linalg.eigvalsh(Sigma_orig))

# Check rank-12 approximation error under recovered Sigma_sol!
R_sol = np.clip(U_mat @ St_p @ U_mat.T, -1.0, 1.0)
# Recompute Ch accurately
asinR = np.arcsin(R_sol)
theta_q = asinR[:, :, None] * GL_U[None, None, :]
s = np.sin(theta_q); c2 = np.cos(theta_q)**2
pos = s >= 0.0
num_pos = np.where(diff2 == 0.0, 0.0, diff2 / np.maximum(2.0 * c2, 1e-300))
exp_pos = num_pos + prod / (1.0 + np.maximum(s, 0.0))
num_neg = np.where(sum2 == 0.0, 0.0, sum2 / np.maximum(2.0 * c2, 1e-300))
exp_neg = num_neg - prod / (1.0 - np.minimum(s, 0.0))
exponent = np.where(pos, exp_pos, exp_neg)
integ = np.where(exponent > 700.0, 0.0, np.exp(-np.clip(exponent, -700.0, 700.0)))
G_sol = R_sol * Phi_outer + (asinR / (2.0 * np.pi)) * np.einsum('ijq,q->ij', (R_sol[:, :, None] - s) * integ, GL_WT)
np.fill_diagonal(G_sol, diag_var)
Ch_sol = G_sol * g1_outer

d2 = g2 / np.sqrt(v2)
M_sol = (d2[:, None] * W2) @ Ch_sol @ (d2[:, None] * W2).T
ev_M = np.linalg.eigvalsh(M_sol)[::-1]
print(f"\nUnder recovered Sigma_sol:")
print(f"  trace(M_sol) = {ev_M.sum():.10f} vs ||g2||^2 = {np.sum(g2**2):.10f}")
print(f"  Exact population rank-12 relative error = {ev_M[12:].sum() / ev_M.sum():.8f} (gate = {W['gate'][0]:.5f})")
print(f"  Top 20 eigenvalues of M_sol:", np.round(ev_M[:20], 4))

np.savez("/work/sigma_recovered.npz", Sigma=Sigma_orig, St_p=St_p, y=sol.x, Ch=Ch_sol, perm=perm)
