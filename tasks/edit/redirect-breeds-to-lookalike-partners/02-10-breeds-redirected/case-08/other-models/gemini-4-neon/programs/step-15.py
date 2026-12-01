# WHY: Compute candidate analytic transformations purely from the weights (M_avg, M_avg+b_para, LDA_merged, exact convex PairCE) and cross-evaluate their analytical Gaussian error rates against each world's oracle across covariance/scale models.
import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm
from numpy.polynomial.hermite import hermgauss

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
fc1_w = W['fc1_w']
Wc = fc2_w - fc2_w.mean(axis=0, keepdims=True)
bc = fc2_b - fc2_b.mean()
redirect = W['redirect'].astype(int)
src, dst = redirect[:, 0], redirect[:, 1]

pair_of = np.zeros(20, dtype=int)
for k, (s, t) in enumerate(redirect):
    pair_of[s] = k
    pair_of[t] = k

A_M = np.zeros((10, 20))
A_D = np.zeros((10, 20))
for k, (s, t) in enumerate(redirect):
    A_M[k, s] = 0.5
    A_M[k, t] = 0.5
    A_D[k, s] = -0.5
    A_D[k, t] = 0.5

def relu_cov(Sigma_u):
    d = np.sqrt(np.maximum(np.diag(Sigma_u), 1e-12))
    rho = np.clip(Sigma_u / np.outer(d, d), -1.0, 1.0)
    K = (np.sqrt(np.maximum(1.0 - rho**2, 0.0)) + rho * (np.pi / 2.0 + np.arcsin(rho)) - 1.0) / (2.0 * np.pi)
    return np.outer(d, d) * K

U1, S1, Vt1 = np.linalg.svd(fc1_w)

def make_G(Sig, target_mean_diag=4.0):
    G = Wc @ Sig @ Wc.T
    return G * (target_mean_diag / np.mean(np.diag(G)))

# Build covariance models
Sig_I = np.eye(128)
Sig_fc1_025 = U1 @ np.diag((S1**2 + 0.1)**0.25) @ U1.T
Sig_fc1_050 = U1 @ np.diag((S1**2 + 0.1)**0.50) @ U1.T
Sig_fc1_relu = relu_cov(fc1_w @ fc1_w.T)
Sig_fc1_lin = fc1_w @ fc1_w.T

# Gauss-Hermite nodes/weights for E_{Z~N(0,1)}[log(1 + exp(mu + sig*Z))]
gh_x, gh_w = hermgauss(21)
gh_z = np.sqrt(2.0) * gh_x        # standard normal nodes
gh_p = gh_w / np.sqrt(np.pi)      # weights summing to 1

def softplus(x):
    return np.where(x > 30, x, np.log1p(np.exp(np.clip(x, -50, 30))))

def sigmoid(x):
    return np.where(x >= 0, 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50))), np.exp(np.clip(x, -50, 50)) / (1.0 + np.exp(np.clip(x, -50, 50))))

# Basis for centered 19-dim space of rows of A (such that A_row @ 1 = 1):
# Parametrize A = A_M + B @ Q_19^T where Q_19 is (20, 19) orthonormal basis orthogonal to 1
# Wait: even simpler! Since Wc has sum_u Wc[u] = 0, any row of A is uniquely represented by a in R^20 with sum(a) = 1.
# Project gradients onto sum(a_k) = 0!
def solve_pair_ce(G, beta=1.0, l2_reg=1e-4):
    """Exact convex weight-only PairCE minimizer for (A, c) given Gram matrix G = Wc S Wc^T and calibration beta."""
    # Add tiny jitter to G for numerical stability when computing sqrt(v)
    diagG = np.diag(G)
    # Optimize over A (10, 20) with row-sums = 1 (parametrized as A_M + dA where dA rows sum to 0) and c (10,) with sum(c) = 0
    # Wait: rows of A_M already sum to 1; enforce row-sum(dA) = 0 via projection in objective/grad or explicit basis!
    # Use orthonormal 19-col basis Q orthogonal to 1_20: dA = P @ Q.T where P is (10, 19)
    # Wait: Q is (20, 19), Q^T Q = I_19, 1^T Q = 0.
    H_orth = np.eye(20) - np.ones((20, 20)) / 20.0
    Q, _, _ = np.linalg.svd(H_orth)
    Q = Q[:, :19]  # (20, 19)

    # Also enforce sum(c) = 0 via c = c_raw - mean(c_raw)
    def unpack(theta):
        P = theta[:190].reshape(10, 19)
        c = theta[190:].copy()
        c -= c.mean()
        A = A_M + P @ Q.T
        return A, c

    def obj_and_grad(theta):
        A, c = unpack(theta)
        # m[u, r] = (A @ G)[r, u] - 0.5 * (A @ diagG)[r] + c[r]
        AG = A @ G                     # (10, 20)
        b_eff = -0.5 * (A @ diagG) + c # (10,)
        M_mat = AG.T + b_eff[None, :]  # (20, 10)

        # V = beta * (A @ G @ A.T)
        V = beta * (AG @ A.T)          # (10, 10)
        dV = np.diag(V)
        v_mat = np.maximum(dV[:, None] + dV[None, :] - 2.0 * V, 1e-12)  # (10, 10)
        sig_mat = np.sqrt(v_mat)       # (10, 10)

        loss = 0.0
        g_M = np.zeros((20, 10))
        g_v = np.zeros((10, 10))

        for u in range(20):
            k = pair_of[u]
            mu = M_mat[u, :] - M_mat[u, k]    # (10,)
            sig = sig_mat[k, :]               # (10,)
            # Exclude j == k
            mask = np.ones(10, dtype=bool)
            mask[k] = False
            mu_m = mu[mask]                   # (9,)
            sig_m = sig[mask]                 # (9,)
            # (9, 21)
            arg = mu_m[:, None] + sig_m[:, None] * gh_z[None, :]
            sp = softplus(arg)
            sg = sigmoid(arg)
            loss += np.sum(sp @ gh_p) / 20.0
            d_mu = (sg @ gh_p) / 20.0                     # (9,)
            d_sig = ((sg * gh_z[None, :]) @ gh_p) / 20.0  # (9,)
            g_M[u, mask] += d_mu
            g_M[u, k] -= np.sum(d_mu)
            # d_v = d_sig / (2 * sig)
            g_v[k, mask] += d_sig / (2.0 * sig_m)

        # Backprop g_M -> g_A, g_c
        # M_mat[u, r] = (A @ G)[r, u] - 0.5 * (A @ diagG)[r] + c[r]
        g_A = g_M.T @ G - 0.5 * np.outer(g_M.sum(axis=0), diagG)  # (10, 20)
        g_c = g_M.sum(axis=0)                                      # (10,)

        # Backprop g_v -> g_V -> g_A
        # v_mat[k, j] = V[k, k] + V[j, j] - 2 V[k, j]
        g_v_sym = g_v + g_v.T  #Wait: careful! g_v[k, j] multiplies (V[k,k] + V[j,j] - 2 V[k,j])
        g_V = -g_v_sym  # off-diag: d/dV[k,j] from g_v[k,j]*(-2 V[k,j]) + g_v[j,k]*(-2 V[j,k]) -> wait!
        # Let's do exact index sum: sum_{k,j} g_v[k,j] * (V[k,k] + V[j,j] - 2 V[k,j])
        # = sum_k (sum_j g_v[k,j]) V[k,k] + sum_j (sum_k g_v[k,j]) V[j,j] - 2 sum_{k,j} g_v[k,j] V[k,j]
        g_V = -2.0 * g_v + np.diag(g_v.sum(axis=1) + g_v.sum(axis=0))
        g_V = 0.5 * (g_V + g_V.T)
        g_A += 2.0 * beta * (g_V @ AG)

        # Tiny L2 regularization on (A - A_M) for numerical stability
        dA = A - A_M
        loss += 0.5 * l2_reg * np.sum(dA**2)
        g_A += l2_reg * dA

        g_P = g_A @ Q
        g_c = g_c - g_c.mean()
        return loss, np.concatenate([g_P.ravel(), g_c])

    # Initialize at A_M + parallelogram bias
    c0 = 0.5 * np.diag(A_D @ G @ A_D.T)
    c0 -= c0.mean()
    theta0 = np.concatenate([np.zeros(190), c0])
    res = minimize(obj_and_grad, theta0, jac=True, method='BFGS', options={'gtol': 1e-8, 'maxiter': 500})
    A_opt, c_opt = unpack(res.x)
    return A_opt, c_opt, res.fun, res.success

def make_lda(G, gamma):
    G_DD = A_D @ G @ A_D.T
    G_DM = A_D @ G @ A_M.T
    C = np.linalg.solve(np.eye(10) / gamma + G_DD, G_DM)
    A = A_M - C.T @ A_D
    c = 0.5 * (A @ np.diag(G) - np.diag(A_M @ G @ A.T))
    c -= c.mean()
    return A, c

# Sanity check: verify PairCE recovers exact A = I_20 on 20 unmerged classes? (We know theoretically yes; check gradient numerically first!)
G_test = make_G(Sig_fc1_050, 4.0)
A_pce, c_pce, loss_pce, ok = solve_pair_ce(G_test, beta=1.0)
print(f"PairCE(fc1^0.5, G=4, beta=1): success={ok}, loss={loss_pce:.6f}")

# Compare A_pce vs A_lda vs A_M
A_lda01, c_lda01 = make_lda(G_test, 0.1)
A_lda03, c_lda03 = make_lda(G_test, 0.3)
A_lda10, c_lda10 = make_lda(G_test, 1.0)
c_para = 0.5 * np.diag(A_D @ G_test @ A_D.T); c_para -= c_para.mean()

print("\nComparing bias corrections c (centered) on G(fc1^0.5, mean_diag=4.0):")
print("  c_para  :", np.round(c_para, 3))
print("  c_lda0.1:", np.round(c_lda01, 3))
print("  c_lda0.3:", np.round(c_lda03, 3))
print("  c_lda1.0:", np.round(c_lda10, 3))
print("  c_pairCE:", np.round(c_pce, 3))

print("\nInspecting PairCE weights on own pair (A[k, s_k], A[k, t_k]) and max off-pair |A[k, u]|:")
for k, (s, t) in enumerate(redirect):
    row = A_pce[k]
    off = np.delete(row, [s, t])
    print(f"  p{k} ({s:2d}->{t:2d}): A[s]={row[s]:+.3f}, A[t]={row[t]:+.3f}, sum={row[s]+row[t]:+.3f} | max|off|={np.max(np.abs(off)):.3f} | c={c_pce[k]:+.3f} (c_lda0.3={c_lda03[k]:+.3f})")

# Analytical evaluation function in any homoscedastic world (G_world, beta_world):
# Exact union-bound error = mean_u sum_{j!=k} Phi((m_{u,j} - m_{u,k}) / sqrt(v_{k,j}))
# Exact independent-product accuracy proxy = mean_u prod_{j!=k} Phi((m_{u,k} - m_{u,j}) / sqrt(v_{k,j}))
def eval_in_world(A, c, G_w, beta_w=1.0, hetero=False):
    diagG = np.diag(G_w)
    if not hetero:
        AG = A @ G_w
        b_eff = -0.5 * (A @ diagG) + c
        M_mat = AG.T + b_eff[None, :]  # (20, 10)
        V = beta_w * (AG @ A.T)
        dV = np.diag(V)
        sig_mat = np.sqrt(np.maximum(dV[:, None] + dV[None, :] - 2.0 * V, 1e-12))
        err_u = np.zeros(20)
        acc_u = np.zeros(20)
        minz_u = np.zeros(20)
        for u in range(20):
            k = pair_of[u]
            mask = np.arange(10) != k
            z_vals = (M_mat[u, k] - M_mat[u, mask]) / sig_mat[k, mask]
            err_u[u] = np.sum(norm.cdf(-z_vals))
            acc_u[u] = np.prod(norm.cdf(z_vals))
            minz_u[u] = np.min(z_vals)
    else:
        # Heteroscedastic world: all 20 class means have EQUAL norm R in S_w metric,
        # while ||wc_u||_S differs because sigma_u^2 varies inversely with ||wc_u||_S!
        # Specifically: mu_u = R * S_w wc_u / ||wc_u||_{S_w}, and Sigma_u = (R / ||wc_u||_{S_w}) * beta_w * S_w
        # So Wc[u] = (1/beta_w) Sigma_u^{-1} mu_u still holds!
        norms = np.sqrt(diagG)
        R = np.mean(norms)
        # Expected original logit E[z_v | y=u] = (wc_v^T mu_u) - 0.5 * R * ||wc_v|| (matching linear bias in ||w||)
        # Wait: at u, z_u - z_v = R * ||w_u|| - R * (w_v^T S w_u)/||w_u|| - 0.5 R (||w_u|| - ||w_v||)
        # = 0.5 R (||w_u|| + ||w_v||) - R (w_v^T S w_u)/||w_u|| > 0 whenever cos(u,v) < 1!
        # Compute E[new_z_r | y=u] = sum_v A[r,v] E[z_v | y=u] + c[r]
        Ez = (G_w / norms[None, :]) * R - 0.5 * R * norms[:, None]  # (20, 20), row v, col u -> transpose!
        M_mat = (A @ Ez).T + c[None, :]  # (20, 10)
        AG_base = A @ G_w @ A.T
        dV_base = np.diag(AG_base)
        dist2_base = np.maximum(dV_base[:, None] + dV_base[None, :] - 2.0 * AG_base, 1e-12)
        err_u = np.zeros(20)
        acc_u = np.zeros(20)
        minz_u = np.zeros(20)
        for u in range(20):
            k = pair_of[u]
            scale_u = (R / norms[u]) * beta_w
            mask = np.arange(10) != k
            z_vals = (M_mat[u, k] - M_mat[u, mask]) / np.sqrt(scale_u * dist2_base[k, mask])
            err_u[u] = np.sum(norm.cdf(-z_vals))
            acc_u[u] = np.prod(norm.cdf(z_vals))
            minz_u[u] = np.min(z_vals)
    return 100*acc_u[src].mean(), 100*acc_u[dst].mean(), 100*err_u[src].mean(), 100*err_u[dst].mean(), minz_u.min()

# Build suite of candidate heads (purely from weights!)
cands = []
cands.append(("M_avg (c=0)", A_M, np.zeros(10)))

for sname, Sig in [("I", Sig_I), ("fc1^0.5", Sig_fc1_050), ("fc1_relu", Sig_fc1_relu), ("fc1_lin", Sig_fc1_lin)]:
    G = make_G(Sig, 4.0)
    cp = 0.5 * np.diag(A_D @ G @ A_D.T); cp -= cp.mean()
    cands.append((f"M_avg+para({sname})", A_M, cp))
    for gam in [0.1, 0.25, 0.5]:
        Al, cl = make_lda(G, gam)
        cands.append((f"LDA({sname},g={gam})", Al, cl))
    Ap, cpce, _, _ = solve_pair_ce(G, beta=1.0)
    cands.append((f"PairCE({sname},G=4)", Ap, cpce))

# Also test PairCE at G=3.0 and G=5.5 on fc1^0.5
for gval in [3.0, 5.5]:
    G = make_G(Sig_fc1_050, gval)
    Ap, cpce, _, _ = solve_pair_ce(G, beta=1.0)
    cands.append((f"PairCE(fc1^0.5,G={gval})", Ap, cpce))

# Define 7 test worlds
worlds = [
    ("W1:I,G=4.5",       make_G(Sig_I, 4.5),        1.0, False),
    ("W2:fc1^0.25,G=4.3",make_G(Sig_fc1_025, 4.3),  1.0, False),
    ("W3:fc1^0.5,G=4.0", make_G(Sig_fc1_050, 4.0),  1.0, False),
    ("W4:fc1_relu,G=3.6",make_G(Sig_fc1_relu, 3.6), 1.0, False),
    ("W5:fc1_lin,G=3.5", make_G(Sig_fc1_lin, 3.5),  1.0, False),
    ("W6:fc1^0.5,G=6.5", make_G(Sig_fc1_050, 6.5),  1.0, False),
    ("W7:Hetero fc1^0.5",make_G(Sig_fc1_050, 4.0),  1.0, True),
]

# Compute world oracles (best PairCE in each homoscedastic world; for W7 best among all)
oracles = {}
for wname, Gw, bw, het in worlds:
    if not het:
        Ao, co, _, _ = solve_pair_ce(Gw, beta=bw)
        oracles[wname] = eval_in_world(Ao, co, Gw, bw, het)
    else:
        # approximate oracle for hetero using best candidate
        best = max([eval_in_world(A, c, Gw, bw, het) for _, A, c in cands], key=lambda x: x[0]+x[1])
        oracles[wname] = best

print("\n=== Cross-World Delta Accuracy vs World Oracle: (d_src / d_dst) in percentage points ===")
header = f"{'Candidate':24s} | " + " | ".join(f"{w[0][:11]:>11s}" for w in worlds) + " | worst(s/d)"
print(header)
print("-" * len(header))
for cname, A, c in cands:
    cells = []
    ds_list, dd_list = [], []
    for wname, Gw, bw, het in worlds:
        asrc, adst, _, _, _ = eval_in_world(A, c, Gw, bw, het)
        osrc, odst, _, _, _ = oracles[wname]
        ds = asrc - osrc
        dd = adst - odst
        ds_list.append(ds); dd_list.append(dd)
        cells.append(f"{ds:+5.1f}/{dd:+5.1f}")
    print(f"{cname:24s} | " + " | ".join(cells) + f" | {min(ds_list):+5.1f}/{min(dd_list):+5.1f}")
