# WHY: Solve the 96 exact moment equations v2[j] = w2_j^T Sigma_h(Sigma) w2_j for the 56 unknown cross-block entries of Sigma using analytical Jacobians.
import numpy as np
from scipy.stats import norm
from scipy.optimize import least_squares
from numpy.polynomial.legendre import leggauss

W1, v1, g1, be1 = W["W1"], W["v1"], W["g1"], W["be1"]
W2, v2 = W["W2"], W["v2"]

blocks = [[0, 1, 4], [2, 10, 11], [3, 7], [5, 6, 8], [9]]
# Permute coordinates into contiguous block order for simplicity
perm = [c for blk in blocks for c in blk]
inv_perm = np.argsort(perm)
W1p = W1[:, perm]

# Block slices in permuted coordinates
blk_slices = []
pos = 0
for blk in blocks:
    blk_slices.append((pos, pos + len(blk)))
    pos += len(blk)

# Map each hidden unit i to its block index
h_block = np.zeros(48, dtype=int)
for i in range(48):
    nz = np.where(np.abs(W1p[i]) > 1e-12)[0]
    for bi, (s, e) in enumerate(blk_slices):
        if nz[0] >= s and nz[-1] < e:
            h_block[i] = bi
            break

# Solve diagonal blocks of Sigma in permuted coordinates
S_diag = np.zeros((12, 12))
S_half = np.zeros((12, 12))  # block-diagonal square root of S_diag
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
    sol, _, _, _ = np.linalg.lstsq(A_blk, v1[rows_in_blk], rcond=None)
    S_blk = np.zeros((k, k))
    S_blk[iu] = sol
    S_blk = S_blk + S_blk.T - np.diag(np.diag(S_blk))
    S_diag[s:e, s:e] = S_blk
    evals, evecs = np.linalg.eigh(S_blk)
    S_half[s:e, s:e] = evecs @ np.diag(np.sqrt(evals)) @ evecs.T

# Whitened normalized rows: W1_tilde[i] = (S_half @ W1p[i]) / sqrt(v1[i])
# Check ||W1_tilde[i]|| = 1
W1_tilde = (W1p @ S_half) / np.sqrt(v1)[:, None]
print("Max | ||W1_tilde[i]||^2 - 1 |:", np.max(np.abs(np.sum(W1_tilde**2, axis=1) - 1.0)))

# List the 56 unknown off-diagonal-block pairs (p, q) in permuted coordinates
off_pairs = []
for b1 in range(len(blocks)):
    s1, e1 = blk_slices[b1]
    for b2 in range(b1 + 1, len(blocks)):
        s2, e2 = blk_slices[b2]
        for p in range(s1, e1):
            for q in range(s2, e2):
                off_pairs.append((p, q))
print("Number of unknown off-diagonal-block entries:", len(off_pairs))
off_p = np.array([pq[0] for pq in off_pairs])
off_q = np.array([pq[1] for pq in off_pairs])

# Precompute Gauss-Legendre nodes
nodes, weights = leggauss(64)
u_nodes = 0.5 * (nodes + 1.0)
u_weights = 0.5 * weights

alpha = be1 / g1
Pa = norm.cdf(alpha)
pa = norm.pdf(alpha)
var_unit = (alpha**2 + 1.0)*Pa + alpha*pa - (alpha*Pa + pa)**2
Pa_outer = np.outer(Pa, Pa)
g1_outer = np.outer(g1, g1)
a_mat = alpha[:, None]
b_mat = alpha[None, :]
apb2 = (a_mat + b_mat)**2
amb2 = (a_mat - b_mat)**2
ab_mat = a_mat * b_mat

# Precompute within-block correlations (constant!)
R_const = W1_tilde @ W1_tilde.T  # diagonal blocks exact, cross-blocks 0

# Precompute cross-block mask
same_block = (h_block[:, None] == h_block[None, :])

def theta_to_Stilde(theta):
    St = np.eye(12)
    St[off_p, off_q] = theta
    St[off_q, off_p] = theta
    return St

def compute_Sigma_h_and_Phi2(St):
    R = W1_tilde @ St @ W1_tilde.T
    # Check if any |R| > 1
    max_abs_R = np.max(np.abs(R[~same_block]))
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
    Phi2 = Pa_outer + int_phi2
    Sigma_h = g1_outer * C_unit
    return Sigma_h, Phi2, max_abs_R

# Precompute (W2_j * g1) weighted outer? Even faster:
# For residual: f[j] = sum_{i,k} W2[j,i] W2[j,k] Sigma_h[i,k] - v2[j]
# For Jacobian: df[j]/dtheta_m = sum_{i,k} W2[j,i] W2[j,k] g1[i] g1[k] Phi2[i,k] * (W1_tilde[i,p]*W1_tilde[k,q] + W1_tilde[i,q]*W1_tilde[k,p])
# Note: W1_tilde[i,p] is nonzero ONLY when i is in block(p), and W1_tilde[k,q] ONLY when k is in block(q)!
# So sum_{i,k} (W2[j,i] g1[i] W1_tilde[i,p]) * Phi2[i,k] * (W2[j,k] g1[k] W1_tilde[k,q]) * 2!
# Let B[j, p, i] = W2[j, i] * g1[i] * W1_tilde[i, p] -> shape (96, 12, 48)
W2g = W2 * g1[None, :]  # (96, 48)
B_tensor = W2g[:, None, :] * W1_tilde.T[None, :, :]  # (96, 12, 48)

def res_and_jac(theta):
    St = theta_to_Stilde(theta)
    Sigma_h, Phi2, max_abs_R = compute_Sigma_h_and_Phi2(St)
    v2_pred = np.einsum("ji,ik,jk->j", W2, Sigma_h, W2)
    res = v2_pred - v2
    # M[j, p, q] = sum_{i,k} B[j,p,i] * Phi2[i,k] * B[j,q,k]
    # First T[j, p, k] = sum_i B[j,p,i] * Phi2[i,k]
    T = np.einsum("jpi,ik->jpk", B_tensor, Phi2)
    M = np.einsum("jpk,jqk->jpq", T, B_tensor)
    jac = 2.0 * M[:, off_p, off_q]
    return res, jac

# Check Jacobian at theta=0 and verify with finite difference!
theta0 = np.zeros(len(off_pairs))
r0, J0 = res_and_jac(theta0)
eps = 1e-6
r_eps, _ = res_and_jac(theta0 + eps * np.eye(len(off_pairs))[0])
fd0 = (r_eps - r0) / eps
print("Jacobian finite-diff check col 0 max err:", np.max(np.abs(fd0 - J0[:, 0])))
s_J0 = np.linalg.svd(J0, compute_uv=False)
print("J(0) singular values min/max:", s_J0.min(), s_J0.max(), "cond:", s_J0.max()/s_J0.min())

# Solve using scipy.optimize.least_squares!
# Wrap with cache so fun and jac don't recompute
cache = {"theta": None, "res": None, "jac": None}
def fun(th):
    if cache["theta"] is None or not np.array_equal(th, cache["theta"]):
        r, J = res_and_jac(th)
        cache["theta"] = th.copy()
        cache["res"] = r
        cache["jac"] = J
    return cache["res"]

def jac(th):
    if cache["theta"] is None or not np.array_equal(th, cache["theta"]):
        r, J = res_and_jac(th)
        cache["theta"] = th.copy()
        cache["res"] = r
        cache["jac"] = J
    return cache["jac"]

sol = least_squares(fun, theta0, jac=jac, method="lm", ftol=1e-15, xtol=1e-15, gtol=1e-15, max_nfev=200)
print("\nLM result:")
print("  success:", sol.success, "status:", sol.status, "nfev:", sol.nfev)
print("  message:", sol.message)
print("  max |res|:", np.max(np.abs(sol.fun)), "rel norm:", np.linalg.norm(sol.fun) / np.linalg.norm(v2))
print("  max rel |res/v2|:", np.max(np.abs(sol.fun) / v2))

St_sol = theta_to_Stilde(sol.x)
eig_St = np.linalg.eigvalsh(St_sol)
print("\nEigenvalues of Stilde_sol:", np.round(eig_St, 8))

# Convert back to original Sigma coordinates
Sigma_p = S_half @ St_sol @ S_half
Sigma_sol = Sigma_p[np.ix_(inv_perm, inv_perm)]
eig_Sig = np.linalg.eigvalsh(Sigma_sol)
print("Eigenvalues of Sigma_sol:", np.round(eig_Sig, 8))

# Check Jacobian conditioning at solution
_, J_sol = res_and_jac(sol.x)
s_Jsol = np.linalg.svd(J_sol, compute_uv=False)
print("J(sol) singular values min/max:", s_Jsol.min(), s_Jsol.max(), "cond:", s_Jsol.max()/s_Jsol.min())
