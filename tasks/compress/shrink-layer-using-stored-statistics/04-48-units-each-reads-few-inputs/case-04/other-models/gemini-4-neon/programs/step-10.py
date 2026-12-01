# WHY: Polish Sigma to machine-precision residual on v2, verify quadrature convergence (64 vs 128 pt), and check global uniqueness via random restarts.
import numpy as np
from scipy.stats import norm
from scipy.optimize import least_squares

W1, b1, m1, v1, g1, be1 = W["W1"], W["b1"], W["m1"], W["v1"], W["g1"], W["be1"]
W2, b2, m2, v2, g2, be2 = W["W2"], W["b2"], W["m2"], W["v2"], W["g2"], W["be2"]

# Reconstruct block partition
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
col_to_block_p = np.zeros(12, dtype=int)
offset = 0
for b_idx, (cols, _) in enumerate(col_groups):
    perm.extend(cols)
    sl = slice(offset, offset + len(cols))
    block_slices.append(sl)
    col_to_block_p[sl] = b_idx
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

def y_to_St(y):
    L = np.zeros((12, 12))
    sl0 = block_slices[0]
    L[sl0, sl0] = np.eye(sl0.stop - sl0.start)
    for a, sl, da, ma, p0, p1 in y_specs:
        Ya = y[p0:p1].reshape(da, ma)
        Sa = np.eye(da) + Ya @ Ya.T
        ev, V = np.linalg.eigh(Sa)
        Da = V @ np.diag(1.0 / np.sqrt(ev)) @ V.T
        L[sl, :ma] = Da @ Ya
        L[sl, sl] = Da
    return L @ L.T

def y_to_St_and_dSt(y):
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
        L[sl, :ma] = Da @ Ya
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
            dDa = -V @ ((V.T @ dSa @ V) / denom) @ V.T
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
B_tensor = W2g[:, :, None] * U_mat[None, :, :]

def make_G_fn(n_gl):
    gl_x, gl_w = np.polynomial.legendre.leggauss(n_gl)
    gl_u = 0.5 * (gl_x + 1.0)
    gl_wt = 0.5 * gl_w
    def G_and_dG(R):
        R = np.clip(R, -1.0, 1.0)
        asinR = np.arcsin(R)
        theta_q = asinR[:, :, None] * gl_u[None, None, :]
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
        dG = Phi_outer + factor * np.einsum('ijq,q->ij', integ, gl_wt)
        G  = R * Phi_outer + factor * np.einsum('ijq,q->ij', (R[:, :, None] - s) * integ, gl_wt)
        np.fill_diagonal(G, diag_var)
        return G, dG
    return G_and_dG

G_and_dG_64 = make_G_fn(64)
G_and_dG_128 = make_G_fn(128)

def fun_y(y):
    St = y_to_St(y)
    G, _ = G_and_dG_64(U_mat @ St @ U_mat.T)
    return np.einsum('ji,ik,jk->j', W2, G * g1_outer, W2) - v2

def jac_y(y):
    St, dSt = y_to_St_and_dSt(y)
    _, dG = G_and_dG_64(U_mat @ St @ U_mat.T)
    tmp = np.einsum('jip,ik->jkp', B_tensor, dG)
    K = np.einsum('jkp,jkq->jpq', tmp, B_tensor)
    return np.einsum('jpq,mpq->jm', K, dSt)

prev = np.load("/work/sigma_recovered.npz")
y_init = prev["y"]

print("Polishing in Y with TRF (x_scale='jac')...")
sol_y = least_squares(fun_y, y_init, jac=jac_y, method='trf', x_scale='jac',
                      xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=500)
print(f"TRF in Y: status={sol_y.status}, nfev={sol_y.nfev}, ||res||={np.linalg.norm(sol_y.fun):.3e}, max_rel={np.max(np.abs(sol_y.fun)/v2):.3e}")
St_p = y_to_St(sol_y.x)
print("Eigenvalues of St_p:", np.linalg.eigvalsh(St_p))

# Also polish directly in off-block theta (57 coords) with PSD-safe LM!
off_pairs = [(p, q) for p in range(12) for q in range(p + 1, 12) if col_to_block_p[p] != col_to_block_p[q]]
off_p = np.array([p for p, q in off_pairs])
off_q = np.array([q for p, q in off_pairs])

def theta_to_St(th):
    S = np.eye(12)
    S[off_p, off_q] = th
    S[off_q, off_p] = th
    return S

def eval_theta(th, G_fn=G_and_dG_64):
    St = theta_to_St(th)
    G, dG = G_fn(U_mat @ St @ U_mat.T)
    res = np.einsum('ji,ik,jk->j', W2, G * g1_outer, W2) - v2
    tmp = np.einsum('jip,ik->jkp', B_tensor, dG)
    K = np.einsum('jkp,jkq->jpq', tmp, B_tensor)
    J = 2.0 * K[:, off_p, off_q]
    return res, J

th = St_p[off_p, off_q].copy()
res, J = eval_theta(th, G_and_dG_128)
lam = 1e-10
print(f"\nDirect theta polish (128-pt GL) start: ||res||={np.linalg.norm(res):.3e}, max_rel={np.max(np.abs(res)/v2):.3e}")
for it in range(1, 30):
    JTJ = J.T @ J
    JTr = J.T @ res
    accepted = False
    for _ in range(25):
        step = -np.linalg.solve(JTJ + lam * np.eye(57), JTr)
        th_try = th + step
        if np.linalg.eigvalsh(theta_to_St(th_try))[0] <= 1e-12:
            lam *= 10.0
            continue
        res_try, J_try = eval_theta(th_try, G_and_dG_128)
        if np.dot(res_try, res_try) < np.dot(res, res):
            th, res, J = th_try, res_try, J_try
            lam = max(lam * 0.2, 1e-16)
            accepted = True
            break
        lam *= 10.0
    if not accepted:
        break
    print(f"  iter {it:2d}: ||res||={np.linalg.norm(res):.3e}, max_rel={np.max(np.abs(res)/v2):.3e}, ||step||={np.linalg.norm(step):.3e}")
    if np.linalg.norm(res) < 1e-14:
        break

St_final = theta_to_St(th)
Sigma_p = L_blk_p @ St_final @ L_blk_p.T
Sigma_orig = Sigma_p[np.ix_(inv_perm, inv_perm)]

# Cross-check 64-pt vs 128-pt GL at St_final
res64, _ = eval_theta(th, G_and_dG_64)
res128, J_th = eval_theta(th, G_and_dG_128)
print(f"\n64-pt vs 128-pt residual diff: {np.max(np.abs(res64 - res128)):.3e}")
print(f"Final 128-pt ||res|| = {np.linalg.norm(res128):.3e}, max_rel = {np.max(np.abs(res128)/v2):.3e}")
print("Eigenvalues of St_final:", np.linalg.eigvalsh(St_final))
print("Eigenvalues of Sigma_orig:", np.linalg.eigvalsh(Sigma_orig))
sv_Jth = np.linalg.svd(J_th, compute_uv=False)
print(f"Direct theta Jacobian at solution: min/max sv = {sv_Jth[-1]:.6e} / {sv_Jth[0]:.6e}, cond = {sv_Jth[0]/sv_Jth[-1]:.2f}")

# Check exact population rank-12 error!
G_final, _ = G_and_dG_128(U_mat @ St_final @ U_mat.T)
Ch_final = G_final * g1_outer
d2 = g2 / np.sqrt(v2)
M_final = (d2[:, None] * W2) @ Ch_final @ (d2[:, None] * W2).T
ev_M = np.linalg.eigvalsh(M_final)[::-1]
print(f"\nExact population metrics at St_final:")
print(f"  trace(M_final) = {ev_M.sum():.15f} vs ||g2||^2 = {np.sum(g2**2):.15f}")
print(f"  Exact population rank-12 relative error = {ev_M[12:].sum() / ev_M.sum():.12f} (gate = {W['gate'][0]:.5f})")
print(f"  Top 20 eigenvalues of M_final:", np.round(ev_M[:20], 4))

# Save exact solution
np.savez("/work/sigma_exact.npz", Sigma=Sigma_orig, St_p=St_final, Ch=Ch_final, perm=perm, inv_perm=inv_perm, y=sol_y.x)

# Test global uniqueness with 5 random restarts!
print("\nTesting global uniqueness with 5 random restarts in Y:")
rng = np.random.default_rng(42)
for seed_i in range(5):
    y_rand = rng.normal(0, 0.5, size=57)
    s_r = least_squares(fun_y, y_rand, jac=jac_y, method='trf', x_scale='jac',
                        xtol=1e-13, ftol=1e-13, gtol=1e-13, max_nfev=300)
    St_r = y_to_St(s_r.x)
    diff_St = np.max(np.abs(St_r - St_final))
    print(f"  restart {seed_i}: ||res||={np.linalg.norm(s_r.fun):.3e}, max |St_r - St_final| = {diff_St:.3e}, nfev={s_r.nfev}")
