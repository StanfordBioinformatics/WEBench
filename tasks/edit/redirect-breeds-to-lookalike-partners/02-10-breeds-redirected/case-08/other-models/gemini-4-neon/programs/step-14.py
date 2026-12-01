# WHY: Test the LDA bias identity across de-spiked covariance models Sigma_within(p) (including accounting for the 14-dog vs 6-cat class-mean shift) and inspect the implied scale S.
import numpy as np

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
fc1_w = W['fc1_w']
fc1_b = W['fc1_b']
Wc = fc2_w - fc2_w.mean(axis=0, keepdims=True)
bc = fc2_b - fc2_b.mean()

U1, S1, Vt1 = np.linalg.svd(fc1_w)
# Dog vs cat indicator (0..5 are cats, 6..19 are dogs)
is_dog = np.array([0]*6 + [1]*14, dtype=float)
is_dog_c = is_dog - is_dog.mean()

# Check residual of Wc @ (0.514 * 1) + bc vs is_dog_c!
y1 = Wc @ (np.ones(128) * 0.514) + bc
y1_c = y1 - y1.mean()
print(f"corr(y1_c, is_dog_c) = {np.corrcoef(y1_c, is_dog_c)[0,1]:+.4f}")

# Check multiple regression: y1_c ~ a * g_c + b * is_dog_c
print("\nTesting S(p) = U1 diag((S1^2 + floor)^p) U1^T (normalized trace) in LDA bias identity:")
print(f"{'Model':22s} | {'r(y1, g)':>9s} | {'R2(g+dog)':>9s} | {'partial_r(g|dog)':>16s} | {'alpha_g':>8s} | {'mean||w||_S^2':>13s} | {'mean_d2':>7s}")
redirect = W['redirect'].astype(int)
A_D = np.zeros((10, 20))
for k, (s, t) in enumerate(redirect):
    A_D[k, t] = 0.5
    A_D[k, s] = -0.5

def relu_cov(Sigma_u):
    d = np.sqrt(np.maximum(np.diag(Sigma_u), 1e-12))
    rho = np.clip(Sigma_u / np.outer(d, d), -1.0, 1.0)
    K = (np.sqrt(np.maximum(1.0 - rho**2, 0.0)) + rho * (np.pi / 2.0 + np.arcsin(rho)) - 1.0) / (2.0 * np.pi)
    return np.outer(d, d) * K

models = [
    ("I (p=0.0)", np.eye(128)),
    ("fc1^0.25", U1 @ np.diag((S1**2 + 0.1)**0.25) @ U1.T),
    ("fc1^0.50 (sqrt)", U1 @ np.diag((S1**2 + 0.1)**0.50) @ U1.T),
    ("fc1^0.75", U1 @ np.diag((S1**2 + 0.1)**0.75) @ U1.T),
    ("fc1^1.00 (lin)", fc1_w @ fc1_w.T),
    ("fc1_relu", relu_cov(fc1_w @ fc1_w.T)),
    ("0.5*I + 0.5*fc1_relu", 0.5 * np.eye(128) + 0.5 * relu_cov(fc1_w @ fc1_w.T) / (np.trace(relu_cov(fc1_w @ fc1_w.T))/128)),
    ("0.3*I + 0.7*fc1_relu", 0.3 * np.eye(128) + 0.7 * relu_cov(fc1_w @ fc1_w.T) / (np.trace(relu_cov(fc1_w @ fc1_w.T))/128)),
]

for name, S in models:
    Sn = S / (np.trace(S) / 128.0)
    G = Wc @ Sn @ Wc.T
    g = np.diag(G)
    g_c = g - g.mean()
    r = np.corrcoef(y1_c, g_c)[0, 1]
    X = np.column_stack([g_c, is_dog_c])
    coef, _, _, _ = np.linalg.lstsq(X, y1_c, rcond=None)
    yhat = X @ coef
    r2 = 1.0 - np.sum((y1_c - yhat)**2) / np.sum(y1_c**2)
    # partial correlation of y1_c and g_c controlling for is_dog_c
    y_res = y1_c - (y1_c @ is_dog_c) / (is_dog_c @ is_dog_c) * is_dog_c
    g_res = g_c - (g_c @ is_dog_c) / (is_dog_c @ is_dog_c) * is_dog_c
    pr = np.corrcoef(y_res, g_res)[0, 1]
    alpha = -2.0 * coef[0]
    mean_G = alpha * g.mean()
    mean_d2 = 0.5 * alpha * np.mean(np.diag(A_D @ G @ A_D.T))
    print(f"{name:22s} | {r:+9.4f} | {r2:9.4f} | {pr:+16.4f} | {alpha:8.3f} | {mean_G:13.3f} | {mean_d2:7.3f}")

# Also check if we solve for a plausible mu_bar >= 0 (minimum ||mu - 0.514*1||^2) that gives exact LDA bias, how close is it to 0.514*1?
print("\nMinimum perturbation ||delta_mu|| / ||0.514*1|| to satisfy Wc @ mu + bc = -0.5 * alpha * (diag(G) - mean):")
for name, S in [("I", np.eye(128)), ("fc1^0.5", U1 @ np.diag((S1**2 + 0.1)**0.5) @ U1.T), ("fc1_relu", relu_cov(fc1_w @ fc1_w.T))]:
    Sn = S / (np.trace(S) / 128.0)
    G = Wc @ Sn @ Wc.T
    g = np.diag(G)
    g_c = g - g.mean()
    alpha = 4.0 / g.mean()  # scale to mean ||w||_S^2 = 4.0
    rhs = -0.5 * alpha * g_c - y1_c
    dmu, _, _, _ = np.linalg.lstsq(Wc, rhs, rcond=None)
    mu_sol = np.ones(128) * 0.514 + dmu
    print(f"  {name:10s} (meanG=4.0): ||dmu||={np.linalg.norm(dmu):.3f} (rel={np.linalg.norm(dmu)/np.linalg.norm(np.ones(128)*0.514):.3f}), min(mu_sol)={mu_sol.min():.3f}, max(mu_sol)={mu_sol.max():.3f}")
