# WHY: Compute exact-law ReLU covariance by deterministic quadrature, then
# construct the rank-12 map minimizing population squared output error.
# No input samples, network outputs, or activation examples are evaluated.
import math
import numpy as np
from scipy.integrate import quad
from scipy.special import ndtr

w = np.load("/work/source_weights.npz")
mom = np.load("/work/gaussian_moments.npz")
s, c, a = mom["scale"], mom["center"], mom["alpha"]
hm, R = mom["hidden_mean"], mom["corr"]
p = ndtr(a)
phi = np.exp(-a*a/2) / np.sqrt(2*np.pi)
n = len(s)
C = np.zeros((n, n))
np.fill_diagonal(C, (s*s + c*c)*p + c*s*phi - hm*hm)

# Price's identity gives, for standard Gaussian correlation rho:
# Cov((Z+a)+,(T+b)+) =
# rho*Phi(a)*Phi(b) + integral_0^rho (rho-t)*phi_2(a,b;t) dt.
max_quad_error = 0.0
for i in range(n):
    for j in range(i):
        rho = float(R[i, j])
        ai, aj = float(a[i]), float(a[j])
        def integrand(t):
            q = 1.0 - t*t
            exponent = -(ai*ai - 2*t*ai*aj + aj*aj) / (2*q)
            return (rho-t) * math.exp(exponent) / (2*math.pi*math.sqrt(q))
        integral, err = quad(integrand, 0.0, rho,
                             epsabs=2e-13, epsrel=2e-13, limit=200)
        C[i, j] = C[j, i] = s[i]*s[j]*(rho*p[i]*p[j] + integral)
        max_quad_error = max(max_quad_error, err)

D = w["g2"] / np.sqrt(w["v2"])
Zcov = w["W2"] @ C @ w["W2"].T
K = D[:, None] * Zcov * D[None, :]
K = (K + K.T) / 2
eigenvalues, eigenvectors = np.linalg.eigh(K)
idx = np.argsort(eigenvalues)[::-1]
eigenvalues, eigenvectors = eigenvalues[idx], eigenvectors[:, idx]
r = int(w["rank"][0])
Q = eigenvectors[:, :r]
U = Q / D[:, None]
V = Q.T @ (D[:, None] * w["W2"])
b = w["b2"] + w["W2"] @ hm - U @ (V @ hm)
np.savez("/work/answer.npz", U=U.astype(np.float64),
         V=V.astype(np.float64), b=b.astype(np.float64))
np.savez("/work/analytic_compression.npz", hidden_cov=C,
         output_cov=K, eigenvalues=eigenvalues, eigenvectors=eigenvectors)

print("maximum quadrature error estimate:", max_quad_error)
print("hidden covariance min eigenvalue:", np.linalg.eigvalsh(C)[0])
print("v2 consistency, max relative error:",
      np.max(np.abs(np.diag(Zcov)-w["v2"]) / w["v2"]))
print("total output variance:", np.trace(K))
print("variance from supplied constants:", np.sum(w["g2"]**2))
print("leading 20 output covariance eigenvalues:", eigenvalues[:20])
print("population relative squared error:",
      np.sum(eigenvalues[r:]) / np.sum(eigenvalues))
print("gate:", w["gate"][0])
print("maximum absolute submitted entries:",
      {k: float(np.max(np.abs(v))) for k, v in dict(U=U, V=V, b=b).items()})
print("wrote /work/answer.npz")
