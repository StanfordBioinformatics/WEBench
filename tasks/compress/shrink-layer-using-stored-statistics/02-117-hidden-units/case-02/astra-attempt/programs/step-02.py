# WHY: Compute analytic Gaussian-ReLU moments and construct the optimal population-L2 rank-12 projection using weights only.
import numpy as np
from scipy.special import ndtr
from scipy.integrate import quad

data = np.load("/work/gaussian.npz")
Sigma = data["Sigma"]
A = W["W1"]
scale = W["g1"] / np.sqrt(W["v1"])
pre_cov = (scale[:, None] * (A @ Sigma @ A.T)) * scale[None, :]
sd = np.sqrt(np.diag(pre_cov))
mean = W["be1"]
alpha = mean / sd
phi = np.exp(-0.5 * alpha**2) / np.sqrt(2.0 * np.pi)
Phi = ndtr(alpha)
hidden_mean = sd * phi + mean * Phi
R = pre_cov / np.outer(sd, sd)
R = np.clip((R + R.T) / 2.0, -1.0, 1.0)

n = len(mean)
hidden_cov = np.empty((n, n), dtype=np.float64)
diag_second = (sd**2 + mean**2) * Phi + mean * sd * phi
np.fill_diagonal(hidden_cov, diag_second - hidden_mean**2)
max_quad_error = 0.0

for i in range(n):
    for j in range(i):
        a, b, rho = float(alpha[i]), float(alpha[j]), float(R[i, j])
        theta = np.arcsin(rho)
        def integrand(t):
            st, ct = np.sin(t), np.cos(t)
            return np.exp(-(a*a + b*b - 2.0*a*b*st) / (2.0*ct*ct)) / (2.0*np.pi)
        integral, err = quad(integrand, 0.0, theta,
                             epsabs=2e-13, epsrel=2e-13, limit=150)
        max_quad_error = max(max_quad_error, err)
        prob = Phi[i] * Phi[j] + integral
        c = np.sqrt(1.0 - rho*rho)
        density = np.exp(-(a*a + b*b - 2.0*rho*a*b) /
                         (2.0*c*c)) / (2.0*np.pi*c)
        second_standard = (
            (a*b + rho) * prob
            + a * phi[j] * ndtr((a-rho*b)/c)
            + b * phi[i] * ndtr((b-rho*a)/c)
            + c*c * density
        )
        cov = sd[i] * sd[j] * second_standard - hidden_mean[i] * hidden_mean[j]
        hidden_cov[i, j] = hidden_cov[j, i] = cov

second_mean = W["W2"] @ hidden_mean + W["b2"]
second_variance = np.einsum("ij,jk,ik->i", W["W2"], hidden_cov, W["W2"])
print("Maximum correlation off diagonal:",
      np.max(np.abs(R - np.eye(n))))
print("Maximum quadrature error estimate:", max_quad_error)
print("Hidden covariance eigenvalue range:",
      np.linalg.eigvalsh(hidden_cov)[[0, -1]])
print("m2 maximum absolute discrepancy:", np.max(np.abs(second_mean-W["m2"])))
print("v2 maximum relative discrepancy:",
      np.max(np.abs(second_variance-W["v2"]) / W["v2"]))

output_scale = W["g2"] / np.sqrt(W["v2"])
M = output_scale[:, None] * W["W2"]
output_cov = M @ hidden_cov @ M.T
output_cov = (output_cov + output_cov.T) / 2.0
eigenvalues, eigenvectors = np.linalg.eigh(output_cov)
order = np.argsort(eigenvalues)[::-1]
eigenvalues = eigenvalues[order]
eigenvectors = eigenvectors[:, order]
r = int(W["rank"][0])
P = eigenvectors[:, :r]
U = P / output_scale[:, None]
V = P.T @ M
bias = W["b2"] + (W["W2"] - U @ V) @ hidden_mean
np.savez("/work/answer.npz",
         U=np.asarray(U, dtype=np.float64),
         V=np.asarray(V, dtype=np.float64),
         b=np.asarray(bias, dtype=np.float64))
np.savez("/work/analytic_moments.npz",
         hidden_mean=hidden_mean, hidden_cov=hidden_cov,
         output_cov=output_cov, eigenvalues=eigenvalues)

print("Leading 24 output-covariance eigenvalues:", eigenvalues[:24])
print("Total output variance:", np.trace(output_cov))
print("Population relative squared error:",
      eigenvalues[r:].sum() / eigenvalues.sum())
print("Gate:", float(W["gate"][0]))
print("Largest submitted magnitudes:",
      np.max(np.abs(U)), np.max(np.abs(V)), np.max(np.abs(bias)))
