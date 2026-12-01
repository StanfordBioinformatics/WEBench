# WHY: Solve the 96 exact analytical variance equations v2(Sigma) = v2 for the 57 off-diagonal entries of Sigma in whitened coordinates using PSD-safe Levenberg-Marquardt.
import numpy as np
from scipy.stats import norm

W1, b1, m1, v1, g1, be1 = W["W1"], W["b1"], W["m1"], W["v1"], W["g1"], W["be1"]
W2, b2, m2, v2, g2, be2 = W["W2"], W["b2"], W["m2"], W["v2"], W["g2"], W["be2"]

# 1. Reconstruct block partition and exact diagonal blocks Sigma_diag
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

Sigma_diag = np.zeros((12, 12))
L_blk = np.zeros((12, 12)) # block-diagonal Cholesky factor of Sigma_diag: Sigma_diag = L_blk @ L_blk.T
col_to_block = np.zeros(12, dtype=int)
for b_idx, (cols, rows) in enumerate(col_groups):
    for c in cols:
        col_to_block[c] = b_idx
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
    xb, _, _, _ = np.linalg.lstsq(Ab, vb, rcond=None)
    Sb = np.zeros((db, db))
    Sb[ii, jj] = xb
    Sb[jj, ii] = xb
    Sigma_diag[np.ix_(cols, cols)] = Sb
    # Symmetric square root for nicer conditioning
    evals, evecs = np.linalg.eigh(Sb)
    L_blk[np.ix_(cols, cols)] = evecs @ np.diag(np.sqrt(evals)) @ evecs.T

# Whitened normalized rows of W1: U_mat[i] = L_blk^T w1_i / sqrt(v1_i)
# Then R(Sigma_tilde) = U_mat @ Sigma_tilde @ U_mat.T, with diag(R) == 1 whenever diag blocks of Sigma_tilde == I
U_mat = (W1 @ L_blk) / np.sqrt(v1)[:, None]
print("Max |diag(U_mat @ U_mat.T) - 1|:", np.max(np.abs(np.sum(U_mat**2, axis=1) - 1.0)))

# List of 57 off-diagonal-block pairs (p, q) with p < q
off_pairs = [(p, q) for p in range(12) for q in range(p + 1, 12) if col_to_block[p] != col_to_block[q]]
off_p = np.array([p for p, q in off_pairs])
off_q = np.array([q for p, q in off_pairs])
n_unk = len(off_pairs)
print("n_unk:", n_unk)

def theta_to_Stilde(theta):
    S = np.eye(12)
    S[off_p, off_q] = theta
    S[off_q, off_p] = theta
    return S

# Vectorized exact G and dG (32-pt GL first for speed, verify with 64-pt at end)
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
W2g = W2 * g1[None, :] # (96, 48)

def eval_v2_and_jac(theta):
    St = theta_to_Stilde(theta)
    R = U_mat @ St @ U_mat.T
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
    
    Ch = G * g1_outer
    v2_pred = np.einsum('ji,ik,jk->j', W2, Ch, W2)
    
    # Jacobian: dv2_j / dSt_pq = 2 * (U_mat^T ((W2g_j W2g_j^T) * dG) U_mat)_pq
    # Let's vectorize cleanly:
    # For each j: M_j = dG * outer(W2g[j], W2g[j]), K_j = U_mat^T M_j U_mat
    # Notice: (U_mat^T diag(W2g[j]) dG diag(W2g[j]) U_mat) = B_j^T dG B_j where B_j = diag(W2g[j]) U_mat = W2g[j][:, None] * U_mat!
    # B has shape (96, 48, 12)
    B = W2g[:, :, None] * U_mat[None, :, :]
    # K = einsum('jip,ik,jkq->jpq', B, dG, B)
    tmp = np.einsum('jip,ik->jkp', B, dG) # (96, 48, 12)
    K = np.einsum('jkp,jkq->jpq', tmp, B) # (96, 12, 12)
    J = 2.0 * K[:, off_p, off_q] # (96, 57)
    return v2_pred, J

# Check Jacobian at theta=0 against finite differences
theta0 = np.zeros(n_unk)
v2_0, J0 = eval_v2_and_jac(theta0)
sv_J0 = np.linalg.svd(J0, compute_uv=False)
print(f"Jacobian at theta=0: shape={J0.shape}, min/max sv = {sv_J0[-1]:.6e} / {sv_J0[0]:.6e}")
print("Bottom 10 sv of J0:", np.round(sv_J0[-10:], 6))

# Finite diff check on 3 random coords
eps = 1e-7
for idx in [0, 20, 56]:
    tp = theta0.copy(); tp[idx] += eps
    tm = theta0.copy(); tm[idx] -= eps
    vp, _ = eval_v2_and_jac(tp)
    vm, _ = eval_v2_and_jac(tm)
    fd = (vp - vm) / (2 * eps)
    print(f"  FD check idx={idx}: max |J - fd| = {np.max(np.abs(J0[:, idx] - fd)):.2e}")

# PSD-safe Levenberg-Marquardt
theta = np.zeros(n_unk)
lam = 1e-2
v2_cur, J_cur = eval_v2_and_jac(theta)
res_cur = v2_cur - v2
cost_cur = 0.5 * np.dot(res_cur, res_cur)
print(f"\nIter  0: ||res|| = {np.linalg.norm(res_cur):.6e}, max_rel = {np.max(np.abs(res_cur)/v2):.6e}, lam_min(St) = 1.0")

for it in range(1, 61):
    JTJ = J_cur.T @ J_cur
    JTr = J_cur.T @ res_cur
    # Try step with damping lam
    accepted = False
    for _ in range(30):
        try:
            step = -np.linalg.solve(JTJ + lam * np.eye(n_unk), JTr)
        except np.linalg.LinAlgError:
            lam *= 10.0
            continue
        # Backtrack if not PSD or cost doesn't decrease
        theta_try = theta + step
        St_try = theta_to_Stilde(theta_try)
        min_ev = np.linalg.eigvalsh(St_try)[0]
        if min_ev <= 1e-9:
            lam *= 5.0
            continue
        v2_try, J_try = eval_v2_and_jac(theta_try)
        res_try = v2_try - v2
        cost_try = 0.5 * np.dot(res_try, res_try)
        if cost_try < cost_cur:
            theta = theta_try
            v2_cur, J_cur, res_cur, cost_cur = v2_try, J_try, res_try, cost_try
            lam = max(lam * 0.3, 1e-15)
            accepted = True
            break
        else:
            lam *= 5.0
    if not accepted:
        print(f"Stopped at iter {it} (no improvement)")
        break
    if it <= 15 or it % 5 == 0 or np.linalg.norm(res_cur) < 1e-12:
        print(f"Iter {it:2d}: ||res|| = {np.linalg.norm(res_cur):.6e}, max_rel = {np.max(np.abs(res_cur)/v2):.6e}, lam_min(St) = {min_ev:.6e}, lam = {lam:.2e}")
    if np.linalg.norm(res_cur) < 1e-13:
        break

St_sol = theta_to_Stilde(theta)
Sigma_sol = L_blk @ St_sol @ L_blk.T
print("\nFinal ||v2_sol - v2||:", np.linalg.norm(res_cur))
print("Final max |v2_sol - v2| / v2:", np.max(np.abs(res_cur) / v2))
print("Eigenvalues of St_sol:", np.linalg.eigvalsh(St_sol))
print("Eigenvalues of Sigma_sol:", np.linalg.eigvalsh(Sigma_sol))
sv_Jsol = np.linalg.svd(J_cur, compute_uv=False)
print(f"Jacobian at solution: min/max sv = {sv_Jsol[-1]:.6e} / {sv_Jsol[0]:.6e}")
print("Bottom 10 sv of J_sol:", np.round(sv_Jsol[-10:], 6))

# Save Sigma_sol temporarily to /work/sigma_sol.npz for inspection
np.savez("/work/sigma_sol.npz", Sigma=Sigma_sol, Stilde=St_sol, theta=theta)
