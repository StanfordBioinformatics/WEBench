# WHY: Implement and verify exact bivariate Gaussian ReLU covariance formula via Owen's T and quadrature, validate on the pure Block-7 row of W2, and inspect the 96x61 Jacobian at block-diagonal Sigma.
import numpy as np
from scipy.stats import norm
from scipy.special import owens_t
import networkx as nx

W1, v1, g1, be1 = W["W1"], W["v1"], W["g1"], W["be1"]
W2, v2, g2, be2 = W["W2"], W["v2"], W["g2"], W["be2"]

def bvnorm_cdf(h, k, rho):
    """Exact bivariate standard normal CDF P(X <= h, Y <= k) for arrays h, k, rho."""
    h = np.asarray(h, dtype=np.float64)
    k = np.asarray(k, dtype=np.float64)
    rho = np.asarray(rho, dtype=np.float64)
    h, k, rho = np.broadcast_arrays(h, k, rho)
    out = np.empty_like(rho)

    # Boundary cases |rho| >= 1 - 1e-15
    m_pos1 = rho >= 1.0 - 1e-15
    m_neg1 = rho <= -1.0 + 1e-15
    m_mid = ~(m_pos1 | m_neg1)

    if np.any(m_pos1):
        out[m_pos1] = norm.cdf(np.minimum(h[m_pos1], k[m_pos1]))
    if np.any(m_neg1):
        out[m_neg1] = np.maximum(norm.cdf(h[m_neg1]) + norm.cdf(k[m_neg1]) - 1.0, 0.0)

    if np.any(m_mid):
        hm, km, rm = h[m_mid], k[m_mid], rho[m_mid]
        s = np.sqrt(1.0 - rm * rm)
        # Owen (1956) formula:
        # Handle hm == 0 or km == 0 carefully via limit:
        # T(0, a) = arctan(a) / (2*pi) -> as h -> 0+, a_h = (k/h - rho)/s -> sign(k)*inf if k!=0, so T(0, +-inf)=+-1/4
        # Better: use safe division with exact branches for h==0 or k==0
        res = np.empty_like(rm)
        z_h = (hm == 0.0)
        z_k = (km == 0.0)
        both_z = z_h & z_k
        only_h = z_h & (~z_k)
        only_k = (~z_h) & z_k
        neither = (~z_h) & (~z_k)

        if np.any(both_z):
            res[both_z] = 0.25 + np.arcsin(rm[both_z]) / (2.0 * np.pi)
        if np.any(only_h):
            # h=0, k!=0: Phi_2(0, k; r) = 0.5*Phi(k) + sign(k)*T(k, -r/s) ... wait, let's check directly:
            # Using symmetry: P(X<=0, Y<=k) = 0.5*Phi(k) - T(k, -r/s) if k>0? Let's use Owen's limit directly:
            # In Owen's formula for h -> 0+: delta = 0 if k >= 0 else 0.5
            # a_h -> +inf if k > 0 else -inf => T(0, a_h) = +0.25 if k > 0 else -0.25
            # a_k = -r / s
            # Wait: 0.5*0.5 + 0.5*Phi(k) - (+0.25) - T(k, -r/s) - 0 = 0.5*Phi(k) - T(k, -r/s) (for k > 0)
            # For k < 0: 0.25 + 0.5*Phi(k) - (-0.25) - T(k, -r/s) - 0.5 = 0.5*Phi(k) - T(k, -r/s) ! SAME!
            # Wait: T(k, -r/s) = -T(k, r/s), so 0.5*Phi(k) + T(k, r/s)!
            kk, rr, ss = km[only_h], rm[only_h], s[only_h]
            res[only_h] = 0.5 * norm.cdf(kk) + owens_t(kk, rr / ss)
        if np.any(only_k):
            hh, rr, ss = hm[only_k], rm[only_k], s[only_k]
            res[only_k] = 0.5 * norm.cdf(hh) + owens_t(hh, rr / ss)
        if np.any(neither):
            hh, kk, rr, ss = hm[neither], km[neither], rm[neither], s[neither]
            ah = (kk / hh - rr) / ss
            ak = (hh / kk - rr) / ss
            delta = np.where(hh * kk < 0.0, 0.5, 0.0)
            res[neither] = 0.5 * (norm.cdf(hh) + norm.cdf(kk)) - owens_t(hh, ah) - owens_t(kk, ak) - delta
        out[m_mid] = res
    return out

# Gauss-Legendre verification of bvnorm_cdf
gl_x, gl_w = np.polynomial.legendre.leggauss(64)
def bvnorm_cdf_quad(h, k, rho):
    theta_max = np.arcsin(np.clip(rho, -1.0, 1.0))
    # map [-1, 1] to [0, theta_max]
    th = 0.5 * theta_max[..., None] * (gl_x + 1.0)
    wt = 0.5 * theta_max[..., None] * gl_w
    st = np.sin(th)
    c2 = np.cos(th)**2
    num = h[..., None]**2 - 2.0 * h[..., None] * k[..., None] * st + k[..., None]**2
    integrand = np.exp(-0.5 * num / np.maximum(c2, 1e-300))
    return norm.cdf(h) * norm.cdf(k) + np.sum(wt * integrand, axis=-1) / (2.0 * np.pi)

# Cross-check bvnorm_cdf vs quadrature across grid including h=0, k=0, +-signs, near +-1
rng = np.random.default_rng(0)
th = np.array([-1.5, -0.3, 0.0, 0.4, 2.1])
tk = np.array([-1.8, -0.2, 0.0, 0.7, 1.3])
tr = np.array([-0.95, -0.5, 0.0, 0.3, 0.95])
H, K, R = np.meshgrid(th, tk, tr, indexing='ij')
err_cdf = np.max(np.abs(bvnorm_cdf(H, K, R) - bvnorm_cdf_quad(H, K, R)))
print(f"Max diff bvnorm_cdf (Owen) vs 64-pt GL quad: {err_cdf:.3e}")

def relu_second_moment(c1, c2, rho):
    """Exact E[max(X + c1, 0) * max(Y + c2, 0)] and its derivative wrt rho (which is Phi_2)."""
    c1, c2, rho = np.broadcast_arrays(np.asarray(c1, float), np.asarray(c2, float), np.asarray(rho, float))
    phi2_cdf = bvnorm_cdf(c1, c2, rho)
    out = np.empty_like(rho)

    m_pos1 = rho >= 1.0 - 1e-15
    m_neg1 = rho <= -1.0 + 1e-15
    m_mid = ~(m_pos1 | m_neg1)

    if np.any(m_pos1):
        a = np.minimum(c1[m_pos1], c2[m_pos1])
        b = np.maximum(c1[m_pos1], c2[m_pos1])
        out[m_pos1] = (a * b + 1.0) * norm.cdf(a) + b * norm.pdf(a)
    if np.any(m_neg1):
        a, b = c1[m_neg1], c2[m_neg1]
        pos = (a + b) > 0.0
        val = np.zeros_like(a)
        if np.any(pos):
            ap, bp = a[pos], b[pos]
            val[pos] = (ap * bp - 1.0) * (norm.cdf(ap) + norm.cdf(bp) - 1.0) + bp * norm.pdf(ap) + ap * norm.pdf(bp)
        out[m_neg1] = val
    if np.any(m_mid):
        a, b, r = c1[m_mid], c2[m_mid], rho[m_mid]
        s = np.sqrt(1.0 - r * r)
        t1 = (b - r * a) / s
        t2 = (a - r * b) / s
        # (1 - r^2) * phi_2(a, b; r) = s / (2*pi) * exp(-(a^2 - 2*r*a*b + b^2)/(2*(1-r^2)))
        q = (a * a - 2.0 * r * a * b + b * b) / (2.0 * (1.0 - r * r))
        term_pdf = (s / (2.0 * np.pi)) * np.exp(-q)
        out[m_mid] = (a * b + r) * phi2_cdf[m_mid] + b * norm.pdf(a) * norm.cdf(t1) + a * norm.pdf(b) * norm.cdf(t2) + term_pdf
    return out, phi2_cdf

# Verify derivative d/drho relu_second_moment == phi2_cdf by central difference
eps = 1e-7
f_p, _ = relu_second_moment(H, K, R + eps)
f_m, _ = relu_second_moment(H, K, R - eps)
_, df_an = relu_second_moment(H, K, R)
print(f"Max finite-diff derivative error of relu_second_moment: {np.max(np.abs((f_p - f_m)/(2*eps) - df_an)):.3e}")

# Now reconstruct block-diagonal Sigma from v1 and test on the pure Block-7 row of W2!
nz_W1 = np.abs(W1) > 1e-12
G = nx.Graph()
G.add_nodes_from(range(12))
for r in range(48):
    cols = np.where(nz_W1[r])[0]
    for i in cols:
        for j in cols:
            if i < j:
                G.add_edge(i, j)
blocks = [sorted(list(c)) for c in nx.connected_components(G)]
blocks.sort(key=lambda b: (len(b), b))

Sigma_bd = np.zeros((12, 12))
for b in blocks:
    rows = [r for r in range(48) if set(np.where(nz_W1[r])[0]).issubset(set(b))]
    k = len(b)
    ii, jj = np.triu_indices(k)
    A_b = np.zeros((len(rows), len(ii)))
    for ri, r in enumerate(rows):
        w = W1[r, b]
        for idx, (i, j) in enumerate(zip(ii, jj)):
            A_b[ri, idx] = w[i] * w[j] * (1.0 if i == j else 2.0)
    sol, _, _, _ = np.linalg.lstsq(A_b, v1[rows], rcond=None)
    for idx, (i, j) in enumerate(zip(ii, jj)):
        Sigma_bd[b[i], b[j]] = Sigma_bd[b[j], b[i]] = sol[idx]

# Compute exact Sigma_h for a given Sigma
c = be1 / np.abs(g1)
sgn_g1 = np.sign(g1) # all +1 here, but keep general
mu_h = np.abs(g1) * (c * norm.cdf(c) + norm.pdf(c))
inv_sv1 = 1.0 / np.sqrt(v1)
U1 = (sgn_g1 * inv_sv1)[:, None] * W1 # so rho = U1 @ Sigma @ U1.T

def compute_Sigma_h(Sigma):
    rho = U1 @ Sigma @ U1.T
    rho = np.clip(rho, -1.0, 1.0)
    np.fill_diagonal(rho, 1.0)
    M2, Phi2 = relu_second_moment(c[:, None], c[None, :], rho)
    g_outer = np.outer(np.abs(g1), np.abs(g1))
    Eh_outer = np.outer(mu_h, mu_h)
    Sigma_h = g_outer * M2 - Eh_outer
    dSigma_h_drho = g_outer * Phi2
    return Sigma_h, dSigma_h_drho, rho

Sigma_h_bd, dSh_bd, rho_bd = compute_Sigma_h(Sigma_bd)
v2_bd = np.einsum('ji,ik,jk->j', W2, Sigma_h_bd, W2)

# Find the pure Block-7 row of W2!
h_to_block = np.zeros(48, dtype=int)
for bi, b in enumerate(blocks):
    for r in range(48):
        if set(np.where(nz_W1[r])[0]).issubset(set(b)):
            h_to_block[r] = bi
nz_W2 = np.abs(W2) > 1e-12
for j in range(96):
    bs = tuple(sorted(set(int(h_to_block[i]) for i in np.where(nz_W2[j])[0])))
    if len(bs) == 1:
        print(f"\nPURE SINGLE-BLOCK ROW j={j}, block={bs}:")
        print(f"  v2[j] true = {v2[j]:.15f}")
        print(f"  v2[j] pred = {v2_bd[j]:.15f}")
        print(f"  rel error  = {abs(v2_bd[j] - v2[j]) / v2[j]:.3e}")

print(f"\nAcross all 96 rows at block-diagonal Sigma_bd: rel_l2(v2_bd - v2) = {np.linalg.norm(v2_bd - v2)/np.linalg.norm(v2):.6f}")

# Check Jacobian of v2 wrt the 61 cross-block entries of Sigma at Sigma = Sigma_bd!
cross_pairs = []
for bi in range(len(blocks)):
    for bj in range(bi + 1, len(blocks)):
        for p in blocks[bi]:
            for q in blocks[bj]:
                cross_pairs.append((min(p, q), max(p, q)))
print(f"\nNumber of cross-block pairs: {len(cross_pairs)}")

# dv2_j / dSigma_{pq} (symmetric perturbation E_{pq} + E_{qp}):
# drho_{ik} / dSigma_{pq} = U1[i,p]*U1[k,q] + U1[i,q]*U1[k,p]
# dv2_j / dSigma_{pq} = sum_{i,k} W2[j,i]*W2[j,k]*dSh[i,k] * (U1[i,p]*U1[k,q] + U1[i,q]*U1[k,p])
#                     = 2 * sum_{i,k} (W2[j,i]*U1[i,p]) * dSh[i,k] * (W2[j,k]*U1[k,q])
# Notice: for j fixed, let A_j = W2[j, :] * dSh * W2[j, :]^T (Wait: elementwise!)
# Actually: dv2_j / dSigma = U1.T @ (dSh * outer(W2[j], W2[j])) @ U1  (then x2 for off-diagonal p<q)
J = np.zeros((96, len(cross_pairs)))
for j in range(96):
    w = W2[j]
    M_j = dSh_bd * np.outer(w, w)
    G_j = U1.T @ M_j @ U1 # 12x12 symmetric
    for idx, (p, q) in enumerate(cross_pairs):
        J[j, idx] = 2.0 * G_j[p, q]

sv_J = np.linalg.svd(J, compute_uv=False)
print(f"Jacobian J (96x61) at Sigma_bd: rank={np.sum(sv_J > 1e-10)}/61, max_sv={sv_J[0]:.6g}, min_sv={sv_J[-1]:.6g}, cond={sv_J[0]/sv_J[-1]:.3g}")
print("Smallest 10 singular values of J:", np.round(sv_J[-10:], 6))
