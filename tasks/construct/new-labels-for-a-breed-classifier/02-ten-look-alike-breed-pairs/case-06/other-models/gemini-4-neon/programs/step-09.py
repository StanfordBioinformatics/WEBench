# WHY: Compute analytic Gaussian-ReLU mean and covariance of fc1 from (W1, b1) and check the 20-class LDA bias identity.
import numpy as np
from scipy.stats import norm

W2 = W["fc2_w"].astype(np.float64)
b2 = W["fc2_b"].astype(np.float64)
W1 = W["fc1_w"].astype(np.float64)
b1 = W["fc1_b"].astype(np.float64)
W2_c = W2 - W2.mean(axis=0, keepdims=True)
b2_c = b2 - b2.mean()

# Load Pass 1 measured g, h (for comparison only — no fitting!)
d1 = np.load("/work/pass_1.npz")
G_tex = d1["source__pooled"][4:].astype(np.float64)
H_tex = d1["source__fc1"][4:].astype(np.float64)
g_mean_emp = G_tex.mean(axis=0)
g_std_emp = G_tex.std(axis=0, ddof=1)
h_mean_emp = H_tex.mean(axis=0)
Cov_h_emp = np.cov(H_tex.T, ddof=1)

print(f"Pass 1 textured g: mean_of_means={g_mean_emp.mean():.3f} (std across ch={g_mean_emp.std():.3f}), "
      f"rms_std={np.sqrt((g_std_emp**2).mean()):.3f}")

def relu_moments(mu_g, sig_g):
    # Pre-activation a = W1 g + b1, assuming g_k iid with mean mu_g, var sig_g^2
    m = mu_g * W1.sum(axis=1) + b1
    s = sig_g * np.linalg.norm(W1, axis=1)
    t = m / (s + 1e-12)
    p = norm.cdf(t)
    phi = norm.pdf(t)
    h_mu = m * p + s * phi
    # Diagonal exact variance of ReLU(N(m, s^2)): E[h^2] = (m^2 + s^2) p + m s phi
    h_var = (m**2 + s**2) * p + m * s * phi - h_mu**2
    # Linearized / Price-first-order off-diagonal covariance: p_i p_j Cov(a_i, a_j)
    # Plus exact second-order Hermite term: 0.5 * (phi_i phi_j / (s_i s_j)) * Cov(a_i, a_j)^2
    Cov_a = (sig_g**2) * (W1 @ W1.T)
    Cov_h = np.outer(p, p) * Cov_a + 0.5 * np.outer(phi / (s + 1e-12), phi / (s + 1e-12)) * (Cov_a**2)
    np.fill_diagonal(Cov_h, h_var)
    return h_mu, p, Cov_h

U2, _, Vt2 = np.linalg.svd(W2_c, full_matrices=False)
Q = Vt2[:19]
A_Ch_emp = Q @ Cov_h_emp @ Q.T
def mat_cos(X, Y):
    return np.sum(X * Y) / (np.linalg.norm(X) * np.linalg.norm(Y) + 1e-12)

print("\nTesting analytic Gaussian-ReLU (W1, b1) across (mu_g, sig_g):")
print(f"{'mu_g':>5s} {'sig_g':>5s} | {'||h_mu||':>8s} {'avg_p':>6s} | {'r(h_mu,emp)':>11s} {'cos(Cov,emp)':>12s} {'tr_W2':>7s} | {'r(z_bar,-0.5q)':>14s} {'slope':>7s}")
for mu_g in [0.0, 0.3, 0.5, 0.6, 0.8, 1.0]:
    for sig_g in [0.4, 0.6, 0.8, 1.0]:
        h_mu, p, Cov_h = relu_moments(mu_g, sig_g)
        z_bar = W2_c @ h_mu + b2_c
        q = np.einsum("ui,ij,uj->u", W2_c, Cov_h, W2_c)
        x = -0.5 * q
        xc, yc = x - x.mean(), z_bar - z_bar.mean()
        r_lda = np.corrcoef(x, z_bar)[0, 1]
        slope = (xc @ yc) / (xc @ xc + 1e-12)
        r_h = np.corrcoef(h_mu, h_mean_emp)[0, 1]
        A_an = Q @ Cov_h @ Q.T
        c_cov = mat_cos(A_an, A_Ch_emp)
        print(f"{mu_g:5.1f} {sig_g:5.1f} | {np.linalg.norm(h_mu):8.2f} {p.mean():6.3f} | {r_h:+11.4f} {c_cov:12.4f} {np.trace(A_an):7.2f} | {r_lda:+14.4f} {slope:7.3f}")

# Check exact breakdown for mu_g=0.6, sig_g=0.6 (matches Pass 1 g mean/std) AND mu_g=0.0, sig_g=0.6
print("\nDetailed check at mu_g=0.0 vs 0.6, sig_g=0.6 vs 0.8:")
for mu_g, sig_g in [(0.0, 0.8), (0.3, 0.6), (0.6, 0.6), (0.6, 0.8)]:
    h_mu, p, Cov_h = relu_moments(mu_g, sig_g)
    z_bar = W2_c @ h_mu + b2_c
    q = np.einsum("ui,ij,uj->u", W2_c, Cov_h, W2_c)
    print(f"\n  (mu_g={mu_g}, sig_g={sig_g}): z_bar std={z_bar.std():.3f}, 0.5*q std={(0.5*q).std():.3f}, "
          f"mean(q)={q.mean():.3f}, ||z_bar - (-0.5q - mean)||={np.std(z_bar + 0.5*q):.3f}")
    # Also check the 10-pair bias correction +1/8 d_c^T Cov_h d_c!
    pairs = [(10,11),(5,6),(14,19),(15,17),(3,4),(0,1),(16,18),(8,9),(12,13),(2,7)]
    D = np.array([W2_c[u] - W2_c[v] for u, v in pairs])
    db = 0.125 * np.einsum("ci,ij,cj->c", D, Cov_h, D)
    db_c = db - db.mean()
    print("  1/8 d_c^T Cov_h d_c (centered):", np.round(db_c, 3))
    print("  raw 1/8 d_c^T Cov_h d_c       :", np.round(db, 3))
