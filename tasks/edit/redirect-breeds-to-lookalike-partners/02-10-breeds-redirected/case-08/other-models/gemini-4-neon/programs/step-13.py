# WHY: Test whether Wc @ 1 (and Wc @ h_mean) encodes the LDA quadratic bias -0.5 * ||wc_u||_S^2, and measure the implied calibration scale S directly from fc2_w.
import numpy as np

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
fc1_w = W['fc1_w']
fc1_b = W['fc1_b']
conv6_w = W['conv6_w']

Wc = fc2_w - fc2_w.mean(axis=0, keepdims=True)
bc = fc2_b - fc2_b.mean()

p1 = np.load("/work/pass_1.npz")
h_nat = p1["source__fc1"][1:]
h_mean_p1 = h_nat.mean(axis=0)
ones_h = np.ones(128) * h_nat.mean()  # uniform positive vector at measured mean(h) ~ 0.514

# Analytical mean(h) proxy from Cho-Saul: E[relu(u)] = sigma_i / sqrt(2*pi), where u = fc1_w g + fc1_b
def relu_cov(Sigma_u):
    d = np.sqrt(np.maximum(np.diag(Sigma_u), 1e-12))
    rho = np.clip(Sigma_u / np.outer(d, d), -1.0, 1.0)
    K = (np.sqrt(np.maximum(1.0 - rho**2, 0.0)) + rho * (np.pi / 2.0 + np.arcsin(rho)) - 1.0) / (2.0 * np.pi)
    return np.outer(d, d) * K

# Also compute E[relu(N(mu, sig^2))] with fc1_b!
from scipy.stats import norm
def relu_mean_std(mu, sig):
    # E[max(0, mu + sig*Z)] = mu * Phi(mu/sig) + sig * phi(mu/sig)
    a = mu / (sig + 1e-12)
    return mu * norm.cdf(a) + sig * norm.pdf(a)

c6_flat = conv6_w.reshape(128, -1)
Sig_f_w = relu_cov(c6_flat @ c6_flat.T)

Sig_list = [
    ("I", np.eye(128)),
    ("fc1_lin", fc1_w @ fc1_w.T),
    ("fc1_relu", relu_cov(fc1_w @ fc1_w.T)),
    ("c6w_fc1_relu", relu_cov(fc1_w @ Sig_f_w @ fc1_w.T)),
]

# Also check E[h_j] from fc1_w row norms + fc1_b (weight-only proxy for mu_bar)
sig_u_fc1 = np.linalg.norm(fc1_w, axis=1)  # std of fc1_w @ g for unit-var g
mu_h_analytic = relu_mean_std(fc1_b, sig_u_fc1)
mu_h_analytic_scaled = mu_h_analytic * (h_nat.mean() / mu_h_analytic.mean())

# Check correlations between (Wc @ mu_proxy + bc) and diag(Wc @ S @ Wc^T)
print("=== Testing LDA identity: Wc @ mu_bar + bc == -0.5 * diag(Wc @ S @ Wc^T) + const ===")
for mname, mu in [("ones * 0.514", ones_h), ("analytic_relu_mean", mu_h_analytic_scaled), ("Pass1 h_mean", h_mean_p1)]:
    y = Wc @ mu + bc
    y_c = y - y.mean()
    print(f"\nProxy mu_bar = {mname} (||mu||={np.linalg.norm(mu):.3f}, std(Wc@mu+bc)={y_c.std():.4f}):")
    for sname, S in Sig_list:
        g_diag = np.diag(Wc @ S @ Wc.T)
        g_c = g_diag - g_diag.mean()
        r = np.corrcoef(y_c, g_c)[0, 1]
        # Fit y_c ~ -0.5 * alpha * g_c  => alpha = -2 * (y_c . g_c) / (g_c . g_c)
        alpha = -2.0 * (y_c @ g_c) / (g_c @ g_c)
        implied_mean_G = alpha * g_diag.mean()
        print(f"  S={sname:14s}: corr(Wc@mu+bc, ||w||_S^2) = {r:+.4f} | implied scale alpha={alpha:+.3f} => implied mean(||w||_S^2)={implied_mean_G:+.3f}")

# Even more directly: check corr(fc2_w.sum(axis=1), ||fc2_w||^2) and corr(Wc.sum(axis=1), ||Wc||^2)!
print("\nDirect row-sum vs row-norm^2 of fc2_w and Wc:")
print(f"  corr(fc2_w.sum(1), ||fc2_w||^2) = {np.corrcoef(fc2_w.sum(1), np.sum(fc2_w**2, 1))[0,1]:+.4f}")
print(f"  corr(Wc.sum(1),    ||Wc||^2)    = {np.corrcoef(Wc.sum(1),    np.sum(Wc**2, 1))[0,1]:+.4f}")
print(f"  corr(Wc.sum(1),    ||Wc||_fc1^2)= {np.corrcoef(Wc.sum(1),    np.diag(Wc @ fc1_w @ fc1_w.T @ Wc.T))[0,1]:+.4f}")

# Print the 20 breeds sorted by ||Wc||_I^2 showing Wc @ ones_h + bc vs -0.5 * alpha * ||Wc||^2
g_I = np.sum(Wc**2, axis=1)
y_1 = Wc @ ones_h + bc
alpha_I = -2.0 * ((y_1 - y_1.mean()) @ (g_I - g_I.mean())) / np.sum((g_I - g_I.mean())**2)
print(f"\nPer-breed check (mu = 0.514*1, alpha_I = {alpha_I:.3f}):")
for u in np.argsort(g_I):
    pred = -0.5 * alpha_I * (g_I[u] - g_I.mean())
    print(f"  u={u:2d}: ||Wc||_I^2={g_I[u]:.3f} | Wc@(0.514*1)+bc={y_1[u]:+.3f} | -0.5*a*(||w||^2-mean)={pred:+.3f} | diff={y_1[u]-pred:+.3f}")
