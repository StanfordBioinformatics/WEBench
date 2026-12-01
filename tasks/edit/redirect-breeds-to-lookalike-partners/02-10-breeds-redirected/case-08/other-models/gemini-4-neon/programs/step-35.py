# WHY: Construct and save the final 20-row output layer to /work/answer.npz using the purely weight-derived 128-dim heteroscedastic ReLU-Gaussian PairCE formulation with exact 20-class bias anchoring, and verify all constraints.
import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm
from numpy.polynomial.hermite import hermgauss

fc2_w = W['fc2_w'].astype(np.float64)
fc2_b = W['fc2_b'].astype(np.float64)
fc1_w = W['fc1_w'].astype(np.float64)
fc1_b = W['fc1_b'].astype(np.float64)
conv6_b = W['conv6_b'].astype(np.float64)
redirect = W['redirect'].astype(int)
src, dst = redirect[:, 0], redirect[:, 1]

# 1. Basic geometry of original fc2 and fc1
Wc = fc2_w - fc2_w.mean(axis=0, keepdims=True)
bc = fc2_b - fc2_b.mean()
pair_of = np.zeros(20, dtype=int)
A_M = np.zeros((10, 20))
for k, (s, t) in enumerate(redirect):
    pair_of[s] = k
    pair_of[t] = k
    A_M[k, s] = 0.5
    A_M[k, t] = 0.5

Qw, _, _ = np.linalg.svd(Wc.T, full_matrices=False)
Qw = Qw[:, :19]
P_in = Qw @ Qw.T
P_orth = np.eye(128) - P_in
U1, S1, _ = np.linalg.svd(fc1_w)

# 2. Pure weight-only analytical pre-ReLU baseline u_0_orth and within-class covariance Sigma_u
def relu_moments_1d(m, s):
    a = m / (s + 1e-12)
    Phi = norm.cdf(a)
    phi = norm.pdf(a)
    mu = m * Phi + s * phi
    m2 = (m**2 + s**2) * Phi + m * s * phi
    return mu, np.maximum(m2 - mu**2, 1e-12), Phi

def relu_cov_shifted(m, Sigma_u):
    s = np.sqrt(np.maximum(np.diag(Sigma_u), 1e-12))
    mu, var, Phi = relu_moments_1d(m, s)
    phi = norm.pdf(m / (s + 1e-12))
    Cov = (Phi[:, None] * Phi[None, :]) * Sigma_u + 0.5 * ((phi / s)[:, None] * (phi / s)[None, :]) * (Sigma_u**2)
    np.fill_diagonal(Cov, var)
    ev, ec = np.linalg.eigh(Cov)
    Cov = (ec * np.maximum(ev, 1e-6)[None, :]) @ ec.T
    return mu, Cov

# Analytical BN-post-ReLU conv6 mean: E[relu(N(conv6_b, 1))]
g_bar_analytic = float(np.mean(relu_moments_1d(conv6_b, np.ones(128))[0]))
print(f"Pure weight-only analytical g_bar = mean(E[relu(N(conv6_b, 1))]) = {g_bar_analytic:.4f}")

u0_orth = P_orth @ (fc1_w @ (np.ones(128) * g_bar_analytic) + fc1_b) + P_in @ fc1_b

# Pre-ReLU within-class covariance proxy: de-spiked fc1_w @ fc1_w.T (p=0.85, floor=0.10), scaled to var_u_in = 5.0
p_exp, floor, var_u_in, G_S_target = 0.85, 0.10, 5.0, 5.0
Su_base = U1 @ np.diag((S1**2 + floor)**p_exp) @ U1.T
vi0 = np.trace(Qw.T @ Su_base @ Qw) / 19.0
Su = Su_base * (var_u_in / vi0)
su = np.sqrt(np.diag(Su))
pe = np.clip(norm.cdf(u0_orth / su), 0.15, 0.95)

# Pre-ReLU breed mean shifts Delta_v = c * Sigma_u @ Wc[v] scaled to G_S_target = 5.0
D0 = (Su @ Wc.T).T
sc0 = G_S_target / np.mean(np.einsum('ij,ij->i', Wc, pe[None, :] * D0))
Delta = D0 * sc0

# Analytical post-ReLU breed means Mu_h (20, 128) and heteroscedastic covariances Covs_h (20, 128, 128)
Mu_h = np.zeros((20, 128))
Covs_h = np.zeros((20, 128, 128))
for v in range(20):
    Mu_h[v], Covs_h[v] = relu_cov_shifted(u0_orth + Delta[v], Su)

# 3. Deterministic 21-point Gauss-Hermite quadrature for exact convex 128-dim heteroscedastic PairCE
gh_x, gh_w = hermgauss(21)
gh_z = np.sqrt(2.0) * gh_x
gh_p = gh_w / np.sqrt(np.pi)
def softplus(x): return np.where(x > 30, x, np.log1p(np.exp(np.clip(x, -50, 30))))
def sigmoid(x): return np.where(x >= 0, 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50))), np.exp(np.clip(x, -50, 50)) / (1.0 + np.exp(np.clip(x, -50, 50))))

l2_in, l2_orth = 0.01, 0.05
def obj_10(th):
    Wk = th[:1280].reshape(10, 128)
    bk = th[1280:]
    M_mat = Mu_h @ Wk.T + bk[None, :]
    loss = 0.0
    g_W = np.zeros((10, 128))
    g_b = np.zeros(10)
    for v in range(20):
        k = pair_of[v]
        mask = np.arange(10) != k
        Wd = Wk[mask] - Wk[k][None, :]
        CW = Wd @ Covs_h[v]
        sig_m = np.sqrt(np.maximum(np.sum(CW * Wd, axis=1), 1e-10))
        mu_m = M_mat[v, mask] - M_mat[v, k]
        arg = mu_m[:, None] + sig_m[:, None] * gh_z[None, :]
        loss += np.sum(softplus(arg) @ gh_p) / 20.0
        sg = sigmoid(arg)
        d_mu = (sg @ gh_p) / 20.0
        d_sig = ((sg * gh_z[None, :]) @ gh_p) / 20.0
        g_b[mask] += d_mu
        g_b[k] -= np.sum(d_mu)
        g_W[mask] += np.outer(d_mu, Mu_h[v])
        g_W[k] -= np.sum(d_mu) * Mu_h[v]
        dWv = (d_sig / sig_m)[:, None] * CW
        g_W[mask] += dWv
        g_W[k] -= np.sum(dWv, axis=0)
    Wkc = Wk - Wk.mean(axis=0, keepdims=True)
    Wi = Wkc @ P_in
    Wo = Wkc @ P_orth
    loss += 0.5 * l2_in * np.sum(Wi**2) + 0.5 * l2_orth * np.sum(Wo**2)
    g_W += l2_in * Wi + l2_orth * Wo
    return loss, np.concatenate([g_W.ravel(), g_b - g_b.mean()])

W_init = A_M @ fc2_w
b_init = A_M @ fc2_b
b_init -= b_init.mean()
res10 = minimize(obj_10, np.concatenate([W_init.ravel(), b_init]), jac=True, method='L-BFGS-B', options={'maxiter': 500, 'ftol': 1e-12, 'gtol': 1e-8})
W10 = res10.x[:1280].reshape(10, 128)
W10 = W10 - W10.mean(axis=0, keepdims=True)  # center across the 10 active target units
b10_raw = res10.x[1280:] - res10.x[1280:].mean()
print(f"10-class 128d HeteroPairCE converged={res10.success}, nit={res10.nit}, loss={res10.fun:.6f}, ||grad||_inf={np.max(np.abs(res10.jac)):.2e}")

# 4. Exact 20-class model-bias anchoring to original fc2_b
M0_20 = Mu_h @ Wc.T
S_20 = np.zeros((20, 20))
for v in range(20):
    Wd = Wc - Wc[v][None, :]
    S_20[v] = np.sqrt(np.maximum(np.sum((Wd @ Covs_h[v]) * Wd, axis=1), 1e-10))

def obj_b20(b):
    b = b - b.mean()
    loss = 0.0
    gb = np.zeros(20)
    for v in range(20):
        mask = np.arange(20) != v
        arg = ((M0_20[v, mask] + b[mask]) - (M0_20[v, v] + b[v]))[:, None] + S_20[v, mask][:, None] * gh_z[None, :]
        loss += np.sum(softplus(arg) @ gh_p) / 20.0
        dm = (sigmoid(arg) @ gh_p) / 20.0
        gb[mask] += dm
        gb[v] -= np.sum(dm)
    return loss, gb - gb.mean()

res20 = minimize(obj_b20, np.zeros(20), jac=True, method='BFGS', options={'gtol': 1e-10})
b20_model = res20.x - res20.x.mean()
print(f"20-class bias anchor converged={res20.success}, std(b20_model)={b20_model.std():.4f}")

A_opt = W10 @ np.linalg.pinv(Wc)  # (10, 20), rows sum to 0
b10 = b10_raw + A_opt @ (bc - b20_model)
b10 -= b10.mean()

# 5. Assemble full 20-row output layer (redirected rows suppressed to w=0, b=-1e4)
new_fc2_w = np.zeros((20, 128), dtype=np.float64)
new_fc2_b = np.full(20, -1e4, dtype=np.float64)
for k in range(10):
    t = dst[k]
    new_fc2_w[t] = W10[k]
    new_fc2_b[t] = b10[k]

np.savez("/work/answer.npz", new_fc2_w=new_fc2_w, new_fc2_b=new_fc2_b)

# Verify saved file thoroughly
chk = np.load("/work/answer.npz")
print("\nSaved /work/answer.npz:")
print("  keys:", sorted(chk.files))
for key in sorted(chk.files):
    arr = chk[key]
    print(f"  {key}: shape={arr.shape}, dtype={arr.dtype}, finite={np.all(np.isfinite(arr))}, max_abs={np.max(np.abs(arr)):.4f}")

print("\nActive target rows summary:")
breeds = [
    "Abyssinian", "Bombay", "BritishSH", "EgyptMau", "MaineCoon",
    "Persian", "AmBulldog", "AmPitBull", "BassetHnd", "Beagle",
    "EngCocker", "EngSetter", "Havanese", "Keeshond", "Leonberger",
    "MinPin", "Newfoundl", "Pomeranian", "Pug", "Yorkshire"
]
for k, (s, t) in enumerate(redirect):
    w = new_fc2_w[t]
    ofrac = np.linalg.norm(P_orth @ w) / np.linalg.norm(w)
    print(f"  unit {t:2d} ({breeds[t]:10s}, absorbs {s:2d} {breeds[s]:10s}): ||w||={np.linalg.norm(w):.3f}, b={new_fc2_b[t]:+.3f}, orth_frac={ofrac:.3f}")
print("Suppressed src rows check: max|w[src]| =", np.max(np.abs(new_fc2_w[src])), "b[src] =", new_fc2_b[src].tolist())
