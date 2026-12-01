# WHY: Inspect the block sparsity pattern of W2 with respect to the 5 W1 blocks, and verify our exact Cov(h_i, h_k) formula and baseline v2 residuals.
import numpy as np
from scipy.stats import norm, multivariate_normal
from numpy.polynomial.legendre import leggauss

W1, v1, g1, be1 = W["W1"], W["v1"], W["g1"], W["be1"]
W2, v2 = W["W2"], W["v2"]

blocks = [[0, 1, 4], [2, 10, 11], [3, 7], [5, 6, 8], [9]]
# Map each hidden unit i in 0..47 to its block
h_block = np.zeros(48, dtype=int)
for i in range(48):
    supp = set(np.where(np.abs(W1[i]) > 1e-12)[0].tolist())
    for bi, blk in enumerate(blocks):
        if supp.issubset(set(blk)):
            h_block[i] = bi
            break

# Check which blocks each row of W2 touches
from collections import Counter
row_block_sets = []
for j in range(96):
    nz = np.where(np.abs(W2[j]) > 1e-12)[0]
    bset = tuple(sorted(set(h_block[nz].tolist())))
    row_block_sets.append(bset)

print("Distribution of block subsets touched by rows of W2:")
for k, cnt in sorted(Counter(row_block_sets).items()):
    print(f"  blocks {k}: {cnt} rows of W2")

# Also check if within a touched block, all hidden units of that block are nonzero
partial_count = 0
for j in range(96):
    nz = set(np.where(np.abs(W2[j]) > 1e-12)[0].tolist())
    for bi in row_block_sets[j]:
        b_units = set(np.where(h_block == bi)[0].tolist())
        if nz.intersection(b_units) != b_units:
            partial_count += 1
print("Number of (row, touched block) pairs with partial zeros:", partial_count)

# Implement exact Cov(max(0, X+a), max(0, Y+b)) via Gauss-Legendre on theta in [0, arcsin(rho)]
# C(a, b, rho) = rho*Phi(a)*Phi(b) + (1/(2*pi)) * int_0^{arcsin(rho)} (rho - sin(t)) * exp(-(a^2 - 2*a*b*sin(t) + b^2)/(2*cos^2(t))) dt
# Test accuracy against exact closed form + scipy multivariate_normal.cdf for several (a, b, rho)
nodes, weights = leggauss(64)
# Map [-1, 1] -> [0, 1]
u_nodes = 0.5 * (nodes + 1.0)
u_weights = 0.5 * weights

def cov_relu_gl(a, b, rho):
    # a, b, rho broadcastable arrays
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    rho = np.clip(np.asarray(rho, dtype=np.float64), -1.0, 1.0)
    Pa = norm.cdf(a)
    Pb = norm.cdf(b)
    theta_max = np.arcsin(rho)
    # shape (..., 64)
    t = theta_max[..., None] * u_nodes
    st = np.sin(t)
    ct2 = np.cos(t)**2
    # Avoid cancellation:
    # For st >= 0: ((a-b)^2 + 2*a*b*(1-st)) / (2*ct2) = (a-b)^2/(2*ct2) + a*b/(1+st)
    # For st < 0:  ((a+b)^2 - 2*a*b*(1+st)) / (2*ct2) = (a+b)^2/(2*ct2) - a*b/(1-st)
    a_e = a[..., None]
    b_e = b[..., None]
    expo = np.where(
        st >= 0,
        (a_e - b_e)**2 / (2.0 * ct2) + (a_e * b_e) / (1.0 + st),
        (a_e + b_e)**2 / (2.0 * ct2) - (a_e * b_e) / (1.0 - st),
    )
    ker = np.exp(-np.minimum(expo, 750.0))
    # Integral for Cov and for Phi2
    int_cov = np.sum(u_weights * (rho[..., None] - st) * ker, axis=-1) * theta_max / (2.0 * np.pi)
    int_phi2 = np.sum(u_weights * ker, axis=-1) * theta_max / (2.0 * np.pi)
    cov = rho * Pa * Pb + int_cov
    phi2 = Pa * Pb + int_phi2
    return cov, phi2

def cov_relu_ref(a, b, rho):
    # Reference using closed form + scipy bivariate normal CDF (for |rho| < 1)
    Pa, Pb = norm.cdf(a), norm.cdf(b)
    pa, pb = norm.pdf(a), norm.pdf(b)
    phi2 = multivariate_normal.cdf([a, b], mean=[0, 0], cov=[[1.0, rho], [rho, 1.0]])
    s = np.sqrt(1.0 - rho**2)
    f2 = np.exp(-(a**2 - 2*rho*a*b + b**2)/(2*(1 - rho**2))) / (2*np.pi*s)
    E = (a*b + rho)*phi2 + b*pa*norm.cdf((b - rho*a)/s) + a*pb*norm.cdf((a - rho*b)/s) + (1 - rho**2)*f2
    E0 = (a*Pa + pa)*(b*Pb + pb)
    return E - E0, phi2

print("\nTesting cov_relu_gl vs closed-form + scipy reference:")
test_cases = [
    (0.0, 0.0, 0.5),
    (-1.5, 0.8, 0.9),
    (-1.5, 0.8, -0.9),
    (0.5, 0.5, 0.999),
    (0.5, 0.51, 0.9999),
    (-1.8, -1.79, 0.9999),
    (0.7, -0.7, -0.9999),
]
for a, b, r in test_cases:
    c1, p1 = cov_relu_gl(a, b, r)
    c2, p2 = cov_relu_ref(a, b, r)
    print(f"  a={a:5.2f} b={b:5.2f} r={r:8.4f}: |dcov|={abs(c1-c2):.3e}, |dphi2|={abs(p1-p2):.3e}")

# Reconstruct Sigma_diag_blocks and check v2 residuals for single-block W2 rows (if any) and all W2 rows!
Sigma_diag = np.zeros((12, 12))
for bi, blk in enumerate(blocks):
    rows_in_blk = [i for i in range(48) if h_block[i] == bi]
    k = len(blk)
    iu = np.triu_indices(k)
    A_blk = np.zeros((len(rows_in_blk), len(iu[0])))
    for r_idx, row in enumerate(rows_in_blk):
        w = W1[row, blk]
        M = np.outer(w, w)
        vec = M[iu].copy()
        vec[iu[0] != iu[1]] *= 2.0
        A_blk[r_idx] = vec
    sol, _, _, _ = np.linalg.lstsq(A_blk, v1[rows_in_blk], rcond=None)
    S_blk = np.zeros((k, k))
    S_blk[iu] = sol
    S_blk = S_blk + S_blk.T - np.diag(np.diag(S_blk))
    for ai, a in enumerate(blk):
        for bi2, b in enumerate(blk):
            Sigma_diag[a, b] = S_blk[ai, bi2]

# Compute exact within-block Sigma_h using Sigma_diag
alpha = be1 / g1
R_diag = (W1 @ Sigma_diag @ W1.T) / np.sqrt(np.outer(v1, v1))
C_unit, _ = cov_relu_gl(alpha[:, None], alpha[None, :], R_diag)
# Fix exact diagonal variance of max(0, X+a): (a^2+1)*Phi(a) + a*phi(a) - (a*Phi(a)+phi(a))^2
Pa = norm.cdf(alpha)
pa = norm.pdf(alpha)
var_unit = (alpha**2 + 1.0)*Pa + alpha*pa - (alpha*Pa + pa)**2
np.fill_diagonal(C_unit, var_unit)
Sigma_h_diag = np.outer(g1, g1) * C_unit
v2_diag = np.einsum("ji,ik,jk->j", W2, Sigma_h_diag, W2)

print("\nv2 comparison using ONLY diagonal blocks of Sigma (zero cross-block covariance):")
for bset in sorted(set(row_block_sets)):
    idxs = [j for j, bs in enumerate(row_block_sets) if bs == bset]
    diff = v2_diag[idxs] - v2[idxs]
    print(f"  W2 rows touching {str(bset):15s} (n={len(idxs):2d}): max|diff|={np.max(np.abs(diff)):.6e}, rel_norm={np.linalg.norm(diff)/np.linalg.norm(v2[idxs]):.6e}")
