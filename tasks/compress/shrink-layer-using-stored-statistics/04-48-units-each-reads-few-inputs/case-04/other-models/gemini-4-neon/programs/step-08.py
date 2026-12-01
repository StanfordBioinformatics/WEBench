# WHY: Diagnose and fix the Jacobian mismatch via componentwise finite-difference checks, then solve v2(Sigma(Y)) = v2 with exact Jacobian.
import numpy as np
from scipy.stats import norm
from scipy.optimize import least_squares

W1, b1, m1, v1, g1, be1 = W["W1"], W["b1"], W["m1"], W["v1"], W["g1"], W["be1"]
W2, b2, m2, v2, g2, be2 = W["W2"], W["b2"], W["m2"], W["v2"], W["g2"], W["be2"]

# Reconstruct blocks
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

L_blk_p = np.zeros((12, 12))
for (cols, rows), sl in zip(col_groups, block_slices):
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
    evals, evecs = np.linalg.eigh(Sb)
    L_blk_p[sl, sl] = evecs @ np.diag(np.sqrt(evals)) @ evecs.T

U_mat = (W1_p @ L_blk_p) / np.sqrt(v1)[:, None]

y_specs = []
pos = 0
for a in range(1, len(block_slices)):
    sl = block_slices[a]
    da = sl.stop - sl.start
    ma = sl.start
    y_specs.append((a, sl, da, ma, pos, pos + da * ma))
    pos += da * ma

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
            dSa = np.zeros((da, da))
            dSa[r, :] += Ya[:, c]
            dSa[:, r] += Ya[:, c]
            dSa_eig = V.T @ dSa @ V
            dDa = -V @ (dSa_eig / denom) @ V.T
            dBa = dDa @ Ya
            dBa[:, c] += Da[:, r]
            dL_rows = np.zeros((da, 12))
            dL_rows[:, :ma] = dBa
            dL_rows[:, sl] = dDa
            M = dL_rows @ L.T
            G_mat = np.zeros((12, 12))
            G_mat[sl, :] += M
            G_mat[:, sl] += M.T
            dSt[p0 + idx] = G_mat
    return St, dSt

# 1. Check y_to_dSt against FD!
rng = np.random.default_rng(0)
y_test = rng.normal(0, 0.3, size=57)
St0, dSt0 = y_to_dSt(y_test)
eps = 1e-7
max_dSt_err = 0.0
for idx in [0, 1, 5, 10, 20, 35, 56]:
    yp = y_test.copy(); yp[idx] += eps
    ym = y_test.copy(); ym[idx] -= eps
    fd_St = (y_to_L_and_St(yp)[1] - y_to_L_and_St(ym)[1]) / (2 * eps)
    err = np.max(np.abs(dSt0[idx] - fd_St))
    max_dSt_err = max(max_dSt_err, err)
print("max |dSt - fd_St|:", max_dSt_err)

# 2. Check dG against FD of G(R)!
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

def G_and_dG(R):
    R = np.clip(R, -1.0, 1.0)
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
    return G, dG

R0 = U_mat @ St0 @ U_mat.T
G0, dG0 = G_and_dG(R0)
Gp, _ = G_and_dG(R0 + eps)
Gm, _ = G_and_dG(R0 - eps)
fd_dG = (Gp - Gm) / (2 * eps)
off_mask = ~np.eye(48, dtype=bool)
print("max off-diag |dG - fd_dG|:", np.max(np.abs(dG0[off_mask] - fd_dG[off_mask])))

# 3. Check dv2 / dSt via K!
W2g = W2 * g1[None, :]
B_tensor = W2g[:, :, None] * U_mat[None, :, :]
tmp = np.einsum('jip,ik->jkp', B_tensor, dG0)
K0 = np.einsum('jkp,jkq->jpq', tmp, B_tensor)
J0 = np.einsum('jpq,mpq->jm', K0, dSt0)

# Compare J0[:, 0] with FD of v2(y)
def v2_of_St(St):
    G, _ = G_and_dG(U_mat @ St @ U_mat.T)
    return np.einsum('ji,ik,jk->j', W2, G * g1_outer, W2)

for idx in [0, 10, 35, 56]:
    yp = y_test.copy(); yp[idx] += eps
    ym = y_test.copy(); ym[idx] -= eps
    fd_v2 = (v2_of_St(y_to_L_and_St(yp)[1]) - v2_of_St(y_to_L_and_St(ym)[1])) / (2 * eps)
    print(f"idx={idx}: max |J - fd_v2| = {np.max(np.abs(J0[:, idx] - fd_v2)):.3e}, max |fd_v2| = {np.max(np.abs(fd_v2)):.3e}")

# Print where dSt0 vs fd_St differs if it does!
if max_dSt_err > 1e-6:
    yp = y_test.copy(); yp[0] += eps
    ym = y_test.copy(); ym[0] -= eps
    fd_St = (y_to_L_and_St(yp)[1] - y_to_L_and_St(ym)[1]) / (2 * eps)
    print("Diff dSt0[0] - fd_St:\n", np.round(dSt0[0] - fd_St, 4))
