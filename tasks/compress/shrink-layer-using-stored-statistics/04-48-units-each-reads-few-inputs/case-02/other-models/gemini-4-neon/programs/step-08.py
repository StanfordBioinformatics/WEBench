# WHY: Verify exact R=+-1 formulas on collinear units, check uniqueness of Sigma_sol across multiple random starts, and write the optimal rank-12 (U, V, b) to /work/answer.npz.
import numpy as np
from scipy.stats import norm
from scipy.optimize import least_squares
from numpy.polynomial.legendre import leggauss

W1, b1, m1, v1, g1, be1 = W["W1"], W["b1"], W["m1"], W["v1"], W["g1"], W["be1"]
W2, b2, m2, v2, g2, be2 = W["W2"], W["b2"], W["m2"], W["v2"], W["g2"], W["be2"]
rank = int(W["rank"][0])

blocks = [[0, 1, 4], [2, 10, 11], [3, 7], [5, 6, 8], [9]]
perm = [c for blk in blocks for c in blk]
inv_perm = np.argsort(perm)
W1p = W1[:, perm]

blk_slices = []
pos = 0
for blk in blocks:
    blk_slices.append((pos, pos + len(blk)))
    pos += len(blk)

h_block = np.zeros(48, dtype=int)
for i in range(48):
    nz = np.where(np.abs(W1p[i]) > 1e-12)[0]
    for bi, (s, e) in enumerate(blk_slices):
        if nz[0] >= s and nz[-1] < e:
            h_block[i] = bi
            break

S_diag = np.zeros((12, 12))
S_half = np.zeros((12, 12))
for bi, (s, e) in enumerate(blk_slices):
    k = e - s
    rows_in_blk = [i for i in range(48) if h_block[i] == bi]
    iu = np.triu_indices(k)
    A_blk = np.zeros((len(rows_in_blk), len(iu[0])))
    for r_idx, row in enumerate(rows_in_blk):
        w = W1p[row, s:e]
        M = np.outer(w, w)
        vec = M[iu].copy()
        vec[iu[0] != iu[1]] *= 2.0
        A_blk[r_idx] = vec
    sol_b, _, _, _ = np.linalg.lstsq(A_blk, v1[rows_in_blk], rcond=None)
    S_blk = np.zeros((k, k))
    S_blk[iu] = sol_b
    S_blk = S_blk + S_blk.T - np.diag(np.diag(S_blk))
    S_diag[s:e, s:e] = S_blk
    evals, evecs = np.linalg.eigh(S_blk)
    S_half[s:e, s:e] = evecs @ np.diag(np.sqrt(evals)) @ evecs.T

W1_tilde = (W1p @ S_half) / np.sqrt(v1)[:, None]

off_pairs = []
for b1_i in range(len(blocks)):
    s1, e1 = blk_slices[b1_i]
    for b2_i in range(b1_i + 1, len(blocks)):
        s2, e2 = blk_slices[b2_i]
        for p in range(s1, e1):
            for q in range(s2, e2):
                off_pairs.append((p, q))
off_p = np.array([pq[0] for pq in off_pairs])
off_q = np.array([pq[1] for pq in off_pairs])

alpha = be1 / g1
Pa = norm.cdf(alpha)
pa = norm.pdf(alpha)
mu_h = g1 * (alpha * Pa + pa)
var_unit = (alpha**2 + 1.0)*Pa + alpha*pa - (alpha*Pa + pa)**2
Pa_outer = np.outer(Pa, Pa)
g1_outer = np.outer(g1, g1)
a_mat = alpha[:, None]
b_mat = alpha[None, :]
apb2 = (a_mat + b_mat)**2
amb2 = (a_mat - b_mat)**2
ab_mat = a_mat * b_mat

nodes, weights = leggauss(128)
u_nodes = 0.5 * (nodes + 1.0)
u_weights = 0.5 * weights

def exact_cov_pm1(a, b, sign):
    E0 = (a * norm.cdf(a) + norm.pdf(a)) * (b * norm.cdf(b) + norm.pdf(b))
    if sign > 0:
        c = min(a, b)
        E = (a * b + 1.0) * norm.cdf(c) + (a + b - c) * norm.pdf(c)
    else:
        if a + b <= 0.0:
            E = 0.0
        else:
            E = (a * b - 1.0) * (norm.cdf(a) + norm.cdf(b) - 1.0) + b * norm.pdf(a) + a * norm.pdf(b)
    return E - E0

def compute_exact(St):
    R = W1_tilde @ St @ W1_tilde.T
    R_clip = np.clip(R, -1.0 + 1e-15, 1.0 - 1e-15)
    theta_max = np.arcsin(R_clip)
    t = theta_max[:, :, None] * u_nodes[None, None, :]
    st = np.sin(t)
    ct2 = np.cos(t)**2
    expo = np.where(
        st >= 0,
        amb2[:, :, None] / (2.0 * ct2) + ab_mat[:, :, None] / (1.0 + st),
        apb2[:, :, None] / (2.0 * ct2) - ab_mat[:, :, None] / (1.0 - st),
    )
    ker = np.exp(-np.minimum(expo, 750.0))
    int_cov = np.einsum("ijk,k->ij", (R_clip[:, :, None] - st) * ker, u_weights) * theta_max / (2.0 * np.pi)
    int_phi2 = np.einsum("ijk,k->ij", ker, u_weights) * theta_max / (2.0 * np.pi)
    C_unit = R_clip * Pa_outer + int_cov
    np.fill_diagonal(C_unit, var_unit)
    # Check and enforce exact R=+-1 for collinear pairs
    for i in range(48):
        for k in range(48):
            if i != k and abs(abs(R[i, k]) - 1.0) < 1e-12:
                C_unit[i, k] = exact_cov_pm1(alpha[i], alpha[k], np.sign(R[i, k]))
    Phi2 = Pa_outer + int_phi2
    return g1_outer * C_unit, Phi2, R

def theta_to_Stilde(theta):
    St = np.eye(12)
    St[off_p, off_q] = theta
    St[off_q, off_p] = theta
    return St

W2g = W2 * g1[None, :]
B_tensor = W2g[:, None, :] * W1_tilde.T[None, :, :]

def solve_from(theta_init):
    cache = {"theta": None, "res": None, "jac": None}
    def _eval(th):
        if cache["theta"] is None or not np.array_equal(th, cache["theta"]):
            St = theta_to_Stilde(th)
            Sigma_h, Phi2, _ = compute_exact(St)
            res = np.einsum("ji,ik,jk->j", W2, Sigma_h, W2) - v2
            T = np.einsum("jpi,ik->jpk", B_tensor, Phi2)
            M = np.einsum("jpk,jqk->jpq", T, B_tensor)
            jac = 2.0 * M[:, off_p, off_q]
            cache["theta"] = th.copy()
            cache["res"] = res
            cache["jac"] = jac
        return cache["res"], cache["jac"]
    return least_squares(lambda t: _eval(t)[0], theta_init, jac=lambda t: _eval(t)[1],
                         method="lm", ftol=1e-15, xtol=1e-15, gtol=1e-15, max_nfev=200)

# 1. Solve from 0
sol0 = solve_from(np.zeros(len(off_pairs)))
St0 = theta_to_Stilde(sol0.x)
Sigma_h_exact, _, R_exact = compute_exact(St0)

# Compare GL vs exact_cov_pm1 on collinear group [18, 26, 47]
print("Collinear pairs check [18, 26, 47]:")
for i in [18, 26, 47]:
    for k in [18, 26, 47]:
        if i < k:
            r = R_exact[i, k]
            c_ex = g1[i]*g1[k]*exact_cov_pm1(alpha[i], alpha[k], np.sign(r))
            # Check what GL alone gives
            theta_m = np.arcsin(np.clip(r, -1+1e-15, 1-1e-15))
            t = theta_m * u_nodes
            st = np.sin(t); ct2 = np.cos(t)**2
            a, b = alpha[i], alpha[k]
            expo = (a-b)**2/(2*ct2) + a*b/(1+st) if r > 0 else (a+b)**2/(2*ct2) - a*b/(1-st)
            ker = np.exp(-np.minimum(expo, 750.0))
            c_gl = g1[i]*g1[k]*(np.clip(r, -1+1e-15, 1-1e-15)*Pa[i]*Pa[k] + np.sum(u_weights*(np.clip(r, -1+1e-15, 1-1e-15)-st)*ker)*theta_m/(2*np.pi))
            print(f"  ({i:2d}, {k:2d}) R={r:+.12f}: exact={c_ex:.12f}, GL128={c_gl:.12f}, |diff|={abs(c_ex-c_gl):.3e}")

print(f"\nMax |v2 residual| with exact_cov_pm1: {np.max(np.abs(np.einsum('ji,ik,jk->j', W2, Sigma_h_exact, W2) - v2)):.3e}")

# 2. Multi-start uniqueness test (8 random valid SPD starting matrices)
rng = np.random.default_rng(42)
print("\nMulti-start uniqueness test:")
for trial in range(8):
    # Create random SPD matrix and normalize its diagonal blocks to identity
    G = rng.standard_normal((12, 12))
    M_spd = G @ G.T + 0.5 * np.eye(12)
    # Block-whiten M_spd so its diagonal blocks are identities!
    B_inv_half = np.zeros((12, 12))
    for s, e in blk_slices:
        ev, ec = np.linalg.eigh(M_spd[s:e, s:e])
        B_inv_half[s:e, s:e] = ec @ np.diag(1.0 / np.sqrt(ev)) @ ec.T
    St_init = B_inv_half @ M_spd @ B_inv_half
    th_init = St_init[off_p, off_q]
    sol_t = solve_from(th_init)
    diff_th = np.max(np.abs(sol_t.x - sol0.x))
    max_res = np.max(np.abs(sol_t.fun))
    print(f"  trial {trial}: nfev={sol_t.nfev:3d}, max|res|={max_res:.3e}, max|theta - theta0|={diff_th:.3e}")

# 3. Compute optimal balanced (U, V, b) and save to /work/answer.npz
d_vec = g2 / np.sqrt(v2)
DW2 = d_vec[:, None] * W2
Cov_y = DW2 @ Sigma_h_exact @ DW2.T
evals_y, evecs_y = np.linalg.eigh(Cov_y)
order_y = np.argsort(evals_y)[::-1]
evals_y = evals_y[order_y]
P_r = evecs_y[:, order_y[:rank]]  # (96, 12), orthonormal columns

U_raw = (1.0 / d_vec)[:, None] * P_r      # (96, 12)
V_raw = P_r.T @ DW2                        # (12, 48)

# Balance column norms of U and row norms of V so entries have balanced modest magnitude
u_norms = np.linalg.norm(U_raw, axis=0)
v_norms = np.linalg.norm(V_raw, axis=1)
scale = np.sqrt(v_norms / u_norms)
U = U_raw * scale[None, :]
V = V_raw / scale[:, None]
UV = U @ V
b = b2 + (W2 - UV) @ mu_h

# Verify UV == U_raw @ V_raw
print("\nMax |U@V - U_raw@V_raw|:", np.max(np.abs(UV - U_raw @ V_raw)))
print("U shape/dtype/max_abs:", U.shape, U.dtype, np.max(np.abs(U)))
print("V shape/dtype/max_abs:", V.shape, V.dtype, np.max(np.abs(V)))
print("b shape/dtype/max_abs:", b.shape, b.dtype, np.max(np.abs(b)))

# Verify exact population error
diff_W = DW2 - d_vec[:, None] * UV
diff_mean = d_vec * ((UV - W2) @ mu_h + (b - b2))
rel_err = (np.sum(diff_mean**2) + np.trace(diff_W @ Sigma_h_exact @ diff_W.T)) / np.sum(g2**2)
print(f"Exact mean-shift term: {np.sum(diff_mean**2):.3e}")
print(f"Exact population relative squared error: {rel_err:.10f} (gate = {float(W['gate'][0]):.10f})")

# Save /work/answer.npz and also save recovered (mu, Sigma_sol) to /work/recovered_law.npz for optional EXECUTE verification
mu, _, _, _ = np.linalg.lstsq(W1, m1 - b1, rcond=None)
Sigma_p = S_half @ St0 @ S_half
Sigma_sol = Sigma_p[np.ix_(inv_perm, inv_perm)]
Sigma_sol = 0.5 * (Sigma_sol + Sigma_sol.T)

np.savez("/work/answer.npz", U=U.astype(np.float64), V=V.astype(np.float64), b=b.astype(np.float64))
np.savez("/work/recovered_law.npz", mu=mu, Sigma=Sigma_sol, mu_h=mu_h, Sigma_h=Sigma_h_exact)
print("Saved /work/answer.npz and /work/recovered_law.npz")
