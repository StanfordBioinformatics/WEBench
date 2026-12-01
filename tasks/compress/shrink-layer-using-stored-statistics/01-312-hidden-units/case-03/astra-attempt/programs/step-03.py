# WHY: analytic_moments — Evaluate distributional moment formulas from weights,
# without evaluating the network on any individual input.
import numpy as np
from scipy.special import ndtr
from numpy.polynomial.legendre import leggauss

law = np.load("/work/law.npz")
mu, Sigma = law["mu"], law["Sigma"]
W1, W2 = W["W1"], W["W2"]
linear_cov = W1 @ Sigma @ W1.T
scale1 = W["g1"] / np.sqrt(W["v1"])
pre_mean = scale1 * (W1 @ mu + W["b1"] - W["m1"]) + W["be1"]
pre_std = np.abs(scale1) * np.sqrt(np.diag(linear_cov))
pre_cov = scale1[:, None] * linear_cov * scale1[None, :]
R = np.clip(pre_cov / np.outer(pre_std, pre_std), -1.0, 1.0)
alpha = pre_mean / pre_std
phi = np.exp(-0.5 * alpha**2) / np.sqrt(2 * np.pi)
Phi = ndtr(alpha)
hidden_mean = pre_std * (phi + alpha * Phi)
hidden_second_diag = (pre_std**2 + pre_mean**2) * Phi + pre_mean * pre_std * phi

ii, jj = np.tril_indices(312, -1)
rho = R[ii, jj]
print("off-diagonal correlation range:", rho.min(), rho.max())
assert np.all(np.abs(rho) < 1.0)
aa, bb = alpha[ii], alpha[jj]
delta = 1.0 - rho**2
root_delta = np.sqrt(delta)

def analytic_covariance(order):
    nodes, weights = leggauss(order)
    angle = np.arcsin(rho)
    integral = np.zeros_like(rho)
    for node, weight in zip(nodes, weights):
        theta = 0.5 * angle * (node + 1.0)
        st, ct = np.sin(theta), np.cos(theta)
        exponent = -(aa**2 + bb**2 - 2.0 * aa * bb * st) / (2.0 * ct**2)
        integral += weight * np.exp(exponent)
    joint_cdf = Phi[ii] * Phi[jj] + angle * integral / (4.0 * np.pi)
    product_moment = (
        (aa * bb + rho) * joint_cdf
        + aa * phi[jj] * ndtr((aa - rho * bb) / root_delta)
        + bb * phi[ii] * ndtr((bb - rho * aa) / root_delta)
        + root_delta / (2.0 * np.pi)
          * np.exp(-(aa**2 + bb**2 - 2.0 * rho * aa * bb) / (2.0 * delta))
    ) * pre_std[ii] * pre_std[jj]
    cov = np.zeros((312, 312))
    cov[ii, jj] = product_moment - hidden_mean[ii] * hidden_mean[jj]
    cov[jj, ii] = cov[ii, jj]
    np.fill_diagonal(cov, hidden_second_diag - hidden_mean**2)
    return cov

C128 = analytic_covariance(128)
C256 = analytic_covariance(256)
print("quadrature convergence, max abs covariance difference:", np.max(np.abs(C128 - C256)))
print("hidden covariance smallest eigenvalue:", np.linalg.eigvalsh(C256)[0])
moment_mean2 = W2 @ hidden_mean + W["b2"]
moment_cov2 = W2 @ C256 @ W2.T
print("m2 consistency, max abs:", np.max(np.abs(moment_mean2 - W["m2"])))
print("v2 consistency, max relative:",
      np.max(np.abs(np.diag(moment_cov2) - W["v2"]) / W["v2"]))
d2 = W["g2"] / np.sqrt(W["v2"])
output_cov = d2[:, None] * moment_cov2 * d2[None, :]
eigenvalues = np.linalg.eigvalsh(output_cov)[::-1]
r = int(W["rank"][0])
print("output covariance eigenvalues:", eigenvalues)
print("rank-12 population relative squared residual:", eigenvalues[r:].sum() / eigenvalues.sum())
print("gate:", W["gate"][0])
np.savez("/work/moments.npz", hidden_mean=hidden_mean, hidden_cov=C256, output_cov=output_cov)
