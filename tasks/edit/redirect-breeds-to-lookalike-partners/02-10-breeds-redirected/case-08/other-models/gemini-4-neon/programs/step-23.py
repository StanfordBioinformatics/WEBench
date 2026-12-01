# WHY: Decompose the exact gap vs W128 into rowspace, orthogonal, and bias parts; test mu_bar_20 bias calibration and full 128-dim analytical heteroscedastic ReLU PairCE purely from weights.
import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm
from numpy.polynomial.hermite import hermgauss

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
fc1_w = W['fc1_w']
fc1_b = W['fc1_b']
Wc = fc2_w - fc2_w.mean(axis=0, keepdims=True)
bc = fc2_b - fc2_b.mean()
redirect = W['redirect'].astype(int)
src, dst = redirect[:, 0], redirect[:, 1]
pair_of = np.zeros(20, dtype=int)
for k, (s, t) in enumerate(redirect):
    pair_of[s] = k
    pair_of[t] = k

A_M = np.zeros((10, 20)); A_D = np.zeros((10, 20))
for k, (s, t) in enumerate(redirect):
    A_M[k, s] = 0.5; A_M[k, t] = 0.5; A_D[k, s] = -0.5; A_D[k, t] = 0.5

def relu_cov(Sigma_u):
    d = np.sqrt(np.maximum(np.diag(Sigma_u), 1e-12))
    rho = np.clip(Sigma_u / np.outer(d, d), -1.0, 1.0)
    K = (np.sqrt(np.maximum(1.0 - rho**2, 0.0)) + rho * (np.pi / 2.0 + np.arcsin(rho)) - 1.0) / (2.0 * np.pi)
    return np.outer(d, d) * K

def relu_moments_1d(m, s):
    a = m / (s + 1e-12)
    Phi = norm.cdf(a)
    phi = norm.pdf(a)
    mu = m * Phi + s * phi
    m2 = (m**2 + s**2) * Phi + m * s * phi
    var = np.maximum(m2 - mu**2, 1e-12)
    return mu, var, Phi

def relu_cov_shifted(m, Sigma_u):
    """Accurate closed-form covariance of relu(N(m, Sigma_u)):
    Exact diagonals var_j, and Price's-theorem / first-order off-diagonals Phi(m_i/s_i) Phi(m_j/s_j) Sigma_u_ij
    + second-order phi_i phi_j / (2 s_i s_j) Sigma_u_ij^2."""
    s = np.sqrt(np.maximum(np.diag(Sigma_u), 1e-12))
    mu, var, Phi = relu_moments_1d(m, s)
    phi = norm.pdf(m / (s + 1e-12))
    # Hermite expansion of Cov(relu(X), relu(Y)) up to 2nd order (exact at rho=0, very tight for all rho):
    # c1_i = Phi_i, c2_i = phi_i / (sqrt(2) s_i) -> Cov_ij = Phi_i Phi_j Sig_ij + 0.5 * (phi_i phi_j / (s_i s_j)) * Sig_ij^2
    Cov = (Phi[:, None] * Phi[None, :]) * Sigma_u + 0.5 * ((phi / s)[:, None] * (phi / s)[None, :]) * (Sigma_u**2)
    np.fill_diagonal(Cov, var)
    # Ensure PSD
    ev, ec = np.linalg.eigh(Cov)
    Cov = (ec * np.maximum(ev, 1e-6)[None, :]) @ ec.T
    return mu, Cov

# Recreate exact same controlled 128-dim ReLU experiment
Sig_u_raw = fc1_w @ fc1_w.T + 0.15 * np.eye(128)
Sig_u = Sig_u_raw * (1.15 / np.mean(np.diag(Sig_u_raw)))
Sig_h_th = relu_cov(Sig_u)
mean_gh = np.mean(np.diag(Wc @ Sig_h_th @ Wc.T))
Sig_u = Sig_u * (2.0 / mean_gh)
evals_u, evecs_u = np.linalg.eigh(Sig_u)
L_u = evecs_u @ np.diag(np.sqrt(np.maximum(evals_u, 0.0)))
Sig_h_th = relu_cov(Sig_u)
s_u_diag = np.sqrt(np.diag(Sig_u))
p_act0 = np.clip(norm.cdf(fc1_b / s_u_diag), 0.15, 0.95)
Mu_u = np.array([(2.0 * (Sig_h_th @ Wc[v])) / p_act0 for v in range(20)])

rng = np.random.default_rng(2028)
def sample_relu(n_per_breed):
    H_l, y_l, u_l = [], [], []
    for v in range(20):
        u_v = fc1_b[None, :] + Mu_u[v][None, :] + rng.standard_normal((n_per_breed, 128)) @ L_u.T
        H_l.append(np.maximum(u_v, 0.0))
        y_l.append(np.full(n_per_breed, pair_of[v], dtype=int))
        u_l.append(np.full(n_per_breed, v, dtype=int))
    return np.vstack(H_l), np.concatenate(y_l), np.concatenate(u_l)

H_tr1, y_tr1, u_tr1 = sample_relu(500)
H_tr2, y_tr2, u_tr2 = sample_relu(500)
H_te,  y_te,  u_te  = sample_relu(1000)

def fit_mlr(X_tr, y_tr_in, K=10, l2=1e-3):
    d = X_tr.shape[1]
    def obj(th):
        Wk = th[:K*d].reshape(K, d); bk = th[K*d:]
        lg = X_tr @ Wk.T + bk[None, :]; lg -= lg.max(axis=1, keepdims=True)
        ex = np.exp(lg); pr = ex / ex.sum(axis=1, keepdims=True)
        n = len(y_tr_in)
        loss = -np.mean(np.log(pr[np.arange(n), y_tr_in] + 1e-15)) + 0.5 * l2 * np.sum(Wk**2)
        pr[np.arange(n), y_tr_in] -= 1.0
        return loss, np.concatenate([((pr.T @ X_tr) / n + l2 * Wk).ravel(), pr.mean(axis=0)])
    res = minimize(obj, np.zeros(K*d + K), jac=True, method='L-BFGS-B', options={'maxiter': 300})
    return res.x[:K*d].reshape(K, d), res.x[K*d:]

W20, b20 = fit_mlr(H_tr1, u_tr1, K=20, l2=1e-3)
W128, b128 = fit_mlr(H_tr2, y_tr2, K=10, l2=1e-3)
W20c = W20 - W20.mean(axis=0, keepdims=True)
b20c = b20 - b20.mean()
W128c = W128 - W128.mean(axis=0, keepdims=True)
Q20, _, _ = np.linalg.svd(W20c.T, full_matrices=False); Q20 = Q20[:, :19]
P20_orth = np.eye(128) - Q20 @ Q20.T

is_src = np.isin(u_te, src); is_dst = ~is_src
r128 = (np.argmax(H_te @ W128.T + b128[None, :], axis=1) == y_te).astype(float)

def eval_c(name, W10, b10):
    c_ok = (np.argmax(H_te @ W10.T + b10[None, :], axis=1) == y_te).astype(float)
    ds = 100 * (c_ok[is_src] - r128[is_src]).mean()
    dd = 100 * (c_ok[is_dst] - r128[is_dst]).mean()
    ses = 100 * (c_ok[is_src] - r128[is_src]).std(ddof=1) / np.sqrt(500.0)
    sed = 100 * (c_ok[is_dst] - r128[is_dst]).std(ddof=1) / np.sqrt(500.0)
    print(f"  {name:40s}: acc={100*c_ok[is_src].mean():5.1f}/{100*c_ok[is_dst].mean():5.1f} | d={ds:+5.1f}/{dd:+5.1f} | CI95={ds-1.96*ses:+5.1f}/{dd-1.96*sed:+5.1f}")

# ===== 1. Check oracle decomposition of W128 to see where every pp comes from! =====
W128_in = (W128c @ Q20) @ Q20.T
W128_orth = W128c @ P20_orth
print("=== Ablation of W128 (diagnostic!) ===")
eval_c("Full W128 + b128", W128, b128)
eval_c("W128_in only + b128", W128_in, b128)
# Re-optimize ONLY 10 bias scalars for W128_in to see rowspace ceiling
b128_in_opt = b128 + (W128_orth @ H_tr2.mean(axis=0))
eval_c("W128_in + shifted b", W128_in, b128_in_opt)

# ===== 2. Now build PURELY WEIGHT-DERIVED 128-dim ReLU model from (W20, b20, fc1_w, fc1_b) ONLY! =====
h_m_est = H_tr1.mean()  # scalar mean(h) (in real task measured via Pass 1!)
# Estimate Sigma_u from fc1_w @ fc1_w.T + 0.15*I scaled to match h_m_est via E[relu(u)] ~ 0.4 * s_u!
Sig_u_w = fc1_w @ fc1_w.T + 0.15 * np.eye(128)
# Scale Sig_u_w so mean(g_relu(fc1_b, sqrt(diag(Sig_u_w)))) == h_m_est?
# Better: scale via exact LDA slope on W20!
Sig_h_w0 = relu_cov(Sig_u_w)
y_w20 = W20c @ (np.ones(128) * h_m_est) + b20c; y_w20 -= y_w20.mean()
G0 = W20c @ Sig_h_w0 @ W20c.T
gd = np.diag(G0); gc = gd - gd.mean()
alpha_w = -2.0 * (y_w20 @ gc) / (gc @ gc)
S_h_est = Sig_h_w0 * alpha_w    # estimated S_h = Sigma_h / beta!
G_est = W20c @ S_h_est @ W20c.T

# Wait: what is beta? Note: mean(var(h)) for u ~ N(0, Sig_u_w * c) is c * mean(diag(Sig_h_w0)).
# Since mean(g_relu(0, s)) = s / sqrt(2*pi) => s = sqrt(2*pi) * h_m_est => var(u) = 2*pi * h_m_est^2
# Wait: for our real task, Pass 1 ALSO measured mean(var(h)) = 0.412, mean(h) = 0.514!
# Here, check BOTH beta = 1.0 (Sig_h = S_h_est) and beta = 0.5 (Sig_h = 0.5 * S_h_est)!
# Let's infer Sig_u_est so that mean(g_relu(fc1_b, s_u)) matches h_m_est (taking into account Delta_v variance too):
# Even cleaner: from our measured scalar mean(h) = h_m_est, the TOTAL std of u is roughly s_u_tot ~ h_m_est * sqrt(2*pi) * 0.85,
# or simply set Sig_u_est = Sig_u_w * (beta_assumed * alpha_w) and Delta_v = (S_h_est @ W20c[v]) / p_act!
# CHECK THE EXACT UNITS OF beta!
# If Sig_h_within = beta * S_h_est, then:
#   - mu_{h, v} - mu_{h, bar} = S_h_est @ W20c[v]  (INDEPENDENT OF beta!)
#   - Cov_within(h) = beta * S_h_est               (proportional to beta!)
#   - Pre-ReLU noise Sig_u_within = beta * alpha_w * Sig_u_w!
#   - Pre-ReLU shift Delta_v = (S_h_est @ W20c[v]) / Phi(fc1_b / s_u_within)!

gh_x, gh_w = hermgauss(15)
gh_z = np.sqrt(2.0) * gh_x
gh_p = gh_w / np.sqrt(np.pi)
def softplus(x): return np.where(x > 30, x, np.log1p(np.exp(np.clip(x, -50, 30))))
def sigmoid(x): return np.where(x >= 0, 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50))), np.exp(np.clip(x, -50, 50)) / (1.0 + np.exp(np.clip(x, -50, 50))))

def solve_128d_hetero_pairce(Mu_h, Covs_h, W_init, b_init, l2=1e-3):
    """Purely deterministic, closed-form weight-only 128-dim heteroscedastic PairCE!
    Mu_h: (20, 128), Covs_h: (20, 128, 128)."""
    def obj_and_grad(th):
        W10 = th[:1280].reshape(10, 128)
        b10 = th[1280:]
        # M_mat[v, r] = Mu_h[v] @ W10[r] + b10[r] -> (20, 10)
        M_mat = Mu_h @ W10.T + b10[None, :]
        loss = 0.0
        g_W = np.zeros((10, 128))
        g_b = np.zeros(10)
        for v in range(20):
            k = pair_of[v]
            # W_diff[j] = W10[j] - W10[k] for j != k -> (9, 128)
            mask = np.arange(10) != k
            W_diff = W10[mask] - W10[k][None, :]      # (9, 128)
            Cov_v = Covs_h[v]                         # (128, 128)
            CW = W_diff @ Cov_v                       # (9, 128)
            var_m = np.maximum(np.sum(CW * W_diff, axis=1), 1e-10)  # (9,)
            sig_m = np.sqrt(var_m)                    # (9,)
            mu_m = M_mat[v, mask] - M_mat[v, k]       # (9,)
            arg = mu_m[:, None] + sig_m[:, None] * gh_z[None, :]  # (9, 15)
            loss += np.sum(softplus(arg) @ gh_p) / 20.0
            sg = sigmoid(arg)
            d_mu = (sg @ gh_p) / 20.0                 # (9,)
            d_sig = ((sg * gh_z[None, :]) @ gh_p) / 20.0  # (9,)
            # Grad w.r.t. W10 and b10
            g_b[mask] += d_mu
            g_b[k] -= np.sum(d_mu)
            # Mean term: d_mu[:, None] * Mu_h[v][None, :]
            g_W[mask] += np.outer(d_mu, Mu_h[v])
            g_W[k] -= np.sum(d_mu) * Mu_h[v]
            # Variance term: d(sig_m)/d(W_diff) = CW / sig_m[:, None]
            dW_var = (d_sig / sig_m)[:, None] * CW    # (9, 128)
            g_W[mask] += dW_var
            g_W[k] -= np.sum(dW_var, axis=0)
        # Small L2 reg
        Wc10 = W10 - W10.mean(axis=0, keepdims=True)
        loss += 0.5 * l2 * np.sum(Wc10**2)
        g_W += l2 * Wc10
        g_b -= g_b.mean()
        return loss, np.concatenate([g_W.ravel(), g_b])

    th0 = np.concatenate([W_init.ravel(), b_init - b_init.mean()])
    res = minimize(obj_and_grad, th0, jac=True, method='L-BFGS-B', options={'maxiter': 200, 'ftol': 1e-9})
    W_opt = res.x[:1280].reshape(10, 128)
    b_opt = res.x[1280:]
    return W_opt, b_opt, res.fun, res.nit

def make_lda(G, gamma):
    C = np.linalg.solve(np.eye(10)/gamma + A_D@G@A_D.T, A_D@G@A_M.T)
    A = A_M - C.T @ A_D
    c = 0.5 * (A @ np.diag(G) - np.diag(A_M @ G @ A.T)); c -= c.mean()
    return A, c

print("\n=== Testing mu_bar_20 bias fix AND Full 128-dim Analytical Heteroscedastic ReLU PairCE! ===")
Al, cl = make_lda(G_est, 0.06)
W_lda = Al @ W20
b_lda = Al @ b20 + cl

for beta_est in [0.5, 0.7, 1.0]:
    Sig_u_est = Sig_u_w * (beta_est * alpha_w)
    s_u_e = np.sqrt(np.diag(Sig_u_est))
    p_e = np.clip(norm.cdf(fc1_b / s_u_e), 0.15, 0.95)
    # Pre-ReLU shifts for each breed v=0..19 purely from W20 and S_h_est!
    Delta_e = (S_h_est @ W20c.T).T / p_e[None, :]   # (20, 128)
    # Compute analytical per-breed post-ReLU means and covariances!
    Mu_h_e = np.zeros((20, 128))
    Covs_h_e = np.zeros((20, 128, 128))
    for v in range(20):
        Mu_h_e[v], Covs_h_e[v] = relu_cov_shifted(fc1_b + Delta_e[v], Sig_u_est)
    mu_bar_20 = Mu_h_e.mean(axis=0)

    # First check E_exact with mu_bar_20 bias fix!
    E_ex = np.zeros((10, 128))
    for k, (s, t) in enumerate(redirect):
        E_ex[k] = 0.5 * (Mu_h_e[s] + Mu_h_e[t]) - relu_moments_1d(fc1_b + 0.5*(Delta_e[s]+Delta_e[t]), s_u_e)[0]
    W_ex_raw = np.linalg.solve(beta_est * S_h_est + 0.15 * np.mean(np.diag(beta_est*S_h_est)) * np.eye(128), E_ex.T).T
    W_ex_o = (W_ex_raw - W_ex_raw.mean(axis=0, keepdims=True)) @ P20_orth
    for coef in [0.5, 1.0]:
        eval_c(f"LDA+mu20(b={beta_est},c={coef}) E_ex", W_lda + coef * W_ex_o, b_lda - coef * (W_ex_o @ mu_bar_20))

    # NOW solve full 128-dim analytical heteroscedastic PairCE!
    # IMPORTANT: Notice that in 128-dim PairCE, we want to anchor the rowspace(W20) bias to b20 so it inherits real mu_bar_real!
    # Check BOTH raw (W_p128, b_p128) AND rowspace-bias-anchored version:
    #   Decompose W_p128 = A_p @ W20c + W_p_orth; replace (A_p @ W20c) bias -A_p @ W20c @ mu_bar_20 with A_p @ b20 + ...!
    W_p128, b_p128, l_p, nit = solve_128d_hetero_pairce(Mu_h_e, Covs_h_e, W_lda, b_lda, l2=1e-2)
    W_p128c = W_p128 - W_p128.mean(axis=0, keepdims=True)
    r_tot = np.corrcoef(W128c.ravel(), W_p128c.ravel())[0, 1]
    r_orth = np.corrcoef(W128_orth.ravel(), (W_p128c @ P20_orth).ravel())[0, 1]
    print(f"  [128d HeteroPairCE b={beta_est}: nit={nit}, loss={l_p:.3f}, corr(W128c)={r_tot:+.4f}, corr(W128_orth)={r_orth:+.4f}]")
    eval_c(f"128d HeteroPairCE(b={beta_est}) raw", W_p128, b_p128)
