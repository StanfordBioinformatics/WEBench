# WHY: Solve for Sigma via nullspace of v1 constraints, then optimize to match v2. Compute optimal U,V,b.
import numpy as np
from scipy.stats import norm, multivariate_normal
from scipy.linalg import lstsq, null_space
from scipy.optimize import least_squares

# Load arrays (they are in W global, but we need to access them; in this environment, W is available as a dict-like? Actually, the problem statement says "Files, preloaded as read-only arrays in W: ...". So we can use W as a dictionary.
W1 = W['W1']
b1 = W['b1']
m1 = W['m1']
v1 = W['v1']
g1 = W['g1']
be1 = W['be1']
W2 = W['W2']
b2 = W['b2']
m2 = W['m2']
v2 = W['v2']
g2 = W['g2']
be2 = W['be2']

n_in = 12
n_h = 48
n_out = 96

# Precompute fixed moments
c = -be1 / g1  # thresholds for w ~ N(0,R)
# Marginal E[h] and Var[h]
E_relu_w = c * norm.cdf(c) + norm.pdf(c)  # actually for w ~ N(0,1)? Wait: earlier we had a = be1/g1 = -c. Then E[ max(0, w_i - c_i) ] with w_i ~ N(0,1)? Actually, h_i = g1_i * max(0, w_i - c_i) where w_i ~ N(0,1). So E[h_i] = g1_i * E[ (w_i - c_i)_+ ]. And E[ (w - c)_+ ] = phi(c) - c * (1 - Phi(c))? Let's derive: For w ~ N(0,1), E[(w - c)_+] = integral_{c}^\infty (w - c) phi(w) dw = phi(c) - c * (1 - Phi(c)). Because integral w phi(w) from c to inf = phi(c). So E_h = g1 * (phi(c) - c * (1 - Phi(c))). But earlier we used a = be1/g1 = -c, and had E_h = g1 * (a * Phi(a) + phi(a)). Since a = -c, Phi(a) = 1 - Phi(c) if symmetric? Actually Phi(a) = Phi(-c) = 1 - Phi(c) for standard normal. Then a * Phi(a) + phi(a) = -c * (1 - Phi(c)) + phi(c). So it's the same. So we can compute E_h directly with that formula. Let's use the one with c.
from scipy.stats import norm as normal_dist
Phi_c = normal_dist.cdf(c)
phi_c = normal_dist.pdf(c)
E_h = g1 * (phi_c - c * (1 - Phi_c))  # since (w - c)_+ expectation
# But wait: check: a = be1/g1 = -c. Our earlier formula: E_h = g1 * (a * Phi(a) + phi(a)). a = -c, Phi(-c) = 1 - Phi(c). So a*Phi(a) + phi(a) = -c*(1-Phi(c)) + phi(c) = phi(c) - c*(1-Phi(c)). Yes.
# Let's verify with earlier computed E_h values.
E_h_alt = g1 * (c * normal_dist.cdf(c) + normal_dist.pdf(c))  # this is wrong because a = -c.
# Actually, let's recompute E_h properly using the formula from a.
a = be1 / g1
E_h_v1 = g1 * (a * normal_dist.cdf(a) + normal_dist.pdf(a))
print("E_h check:", np.max(np.abs(E_h_v1 - E_h)))  # should be 0 if E_h computed correctly.

# But E_h formula above with c: E_h = g1 * (phi_c - c * (1 - Phi_c)). Let's test.
E_h_test = g1 * (phi_c - c * (1 - Phi_c))
print("E_h test diff:", np.max(np.abs(E_h_v1 - E_h_test)))
# We'll use E_h_v1.

E_h = E_h_v1

# Build linear operator A: v1 = A @ sigma_lower
n = n_in
p = n_h
# lower triangular indices (a,b) with a>=b
lt_rows = []
lt_cols = []
lt_idx = {}
k = 0
for a in range(n):
    for b in range(a+1):
        lt_rows.append(a)
        lt_cols.append(b)
        lt_idx[(a,b)] = k
        k += 1
num_lt = k
A = np.zeros((p, num_lt))
for i in range(p):
    for a in range(n):
        for b in range(a+1):
            if a == b:
                A[i, lt_idx[(a,b)]] = W1[i,a] * W1[i,b]
            else:
                A[i, lt_idx[(a,b)]] = 2 * W1[i,a] * W1[i,b]

# Particular solution for sigma_lt
sigma0_lt, res, rank_A, s = lstsq(A, v1, rcond=None)
print("Rank A:", rank_A)
print("Residual:", np.linalg.norm(A @ sigma0_lt - v1))

# Nullspace of A
N_lt = null_space(A)  # shape (78, dim_null)
dim_null = N_lt.shape[1]
print("Nullspace dimension:", dim_null)

# Function to build Sigma from t
def build_Sigma(t):
    sigma_lt = sigma0_lt + N_lt @ t
    Sigma = np.zeros((n, n))
    for (a,b), idx in lt_idx.items():
        Sigma[a,b] = sigma_lt[idx]
        if a != b:
            Sigma[b,a] = sigma_lt[idx]
    return Sigma

# Function to compute v2_pred from Sigma
def compute_v2_pred(Sigma):
    Cov_z1 = W1 @ Sigma @ W1.T
    # R correlation matrix
    std1 = np.sqrt(v1)
    R = Cov_z1 / np.outer(std1, std1)
    # Clip R to [-1+1e-8, 1-1e-8] for numerical stability
    R = np.clip(R, -0.99999999, 0.99999999)
    # Compute S matrix: S_{ij} = E[ (w_i - c_i)_+ (w_j - c_j)_+ ] with w ~ N(0, R)
    S = np.zeros((n_h, n_h))
    for i in range(n_h):
        for j in range(i, n_h):
            rho = R[i,j]
            ci = c[i]
            cj = c[j]
            # I00
            if abs(rho) > 0.99999:
                # degenerate case: rho ~ 1 or -1
                # handle limit
                if rho > 0:
                    # w_i = w_j
                    # P(w_i > ci, w_j > cj) = P(w > max(ci, cj))
                    cm = max(ci, cj)
                    I00 = 1 - normal_dist.cdf(cm)
                    I10 = phi_cm = normal_dist.pdf(cm)
                    I01 = I10
                    I11 = I10  # since w_i = w_j, product w_i w_j = w^2, but expectation? Actually, if w_i = w_j = w, then w_i w_j = w^2, so I11 = E[w^2 I(w>max(ci,cj))]. 
                    # We'll just set S to something; but unlikely.
                else:
                    # rho = -1: w_i = -w_j
                    # complex; for now use limit formula or skip
                    pass
                # For simplicity, we'll avoid degenerate by clipping earlier.
                # Since we clipped to 0.99999999, rho won't be exactly 1.
            # Use formulas
            s_val = np.sqrt(1 - rho**2)
            # I00 = Phi_2(-ci, -cj; rho)
            I00 = multivariate_normal.cdf([-ci, -cj], mean=[0,0], cov=[[1, rho], [rho, 1]])
            # I10 = E[ w_i I(w_i>ci, w_j>cj) ]
            Phi_rho_ci_cj = normal_dist.cdf( (rho * ci - cj) / s_val )
            Phi_rho_cj_ci = normal_dist.cdf( (rho * cj - ci) / s_val )
            I10 = normal_dist.pdf(ci) * Phi_rho_ci_cj + rho * normal_dist.pdf(cj) * Phi_rho_cj_ci
            I01 = normal_dist.pdf(cj) * Phi_rho_cj_ci + rho * normal_dist.pdf(ci) * Phi_rho_ci_cj
            # I11
            phi2 = 1/(2*np.pi*s_val) * np.exp( - (ci**2 - 2*rho*ci*cj + cj**2) / (2*s_val**2) )
            I11 = rho * I00 + rho * ci * normal_dist.pdf(ci) * Phi_rho_ci_cj + rho * cj * normal_dist.pdf(cj) * Phi_rho_cj_ci + (1 - rho**2) * phi2
            # M = I11 - cj * I10 - ci * I01 + ci*cj * I00  (corrected)
            M_val = I11 - cj * I10 - ci * I01 + ci * cj * I00
            S[i,j] = M_val
            S[j,i] = M_val
    M_h = np.diag(g1) @ S @ np.diag(g1)
    Cov_h = M_h - np.outer(E_h, E_h)
    v2_pred = np.sum(W2 * (Cov_h @ W2.T).T, axis=0)  # diag(W2 @ Cov_h @ W2.T) - careful: for each j, sum_i (W2 @ Cov_h)_{j,i} * W2[j,i]? Better: np.einsum('ij,jk,ik->i', W2, Cov_h, W2) or use: np.sum((W2 @ Cov_h) * W2, axis=1)
    v2_pred = np.sum((W2 @ Cov_h) * W2, axis=1)
    return v2_pred

# Quick test with sigma0
Sigma0 = build_Sigma(np.zeros(dim_null))
v2_pred0 = compute_v2_pred(Sigma0)
print("v2 error with sigma0:", np.max(np.abs(v2_pred0 - v2)))
print("v2 relative error:", np.max(np.abs(v2_pred0 - v2) / v2))
