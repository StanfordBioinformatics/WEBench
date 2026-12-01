# WHY: Construct a rank-12 layer from analytic Gaussian summary statistics
# and weight decompositions, without sampled inputs or network evaluations.
import numpy as np
from scipy.special import ndtr
from scipy.integrate import quad

w = dict(np.load("/work/source_weights.npz"))
Sigma = np.load("/work/law.npz")["Sigma"]
A = w["W1"]
sd = np.abs(w["g1"])
beta = w["be1"]
a = beta / sd
phi = np.exp(-a*a/2) / np.sqrt(2*np.pi)
Phi = ndtr(a)
eta = sd * (phi + a*Phi)

raw_cov = A @ Sigma @ A.T
rho = raw_cov / np.sqrt(w["v1"][:, None] * w["v1"][None, :])
rho *= np.sign(w["g1"])[:, None] * np.sign(w["g1"])[None, :]
rho = (rho + rho.T)/2
off = rho[np.triu_indices(len(a), 1)]
print("off-diagonal correlation range:", off.min(), off.max())
print("standardized variance residual:", np.max(np.abs(np.diag(rho)-1)))
np.fill_diagonal(rho, 1.0)

second = np.zeros((len(a), len(a)))
np.fill_diagonal(second, sd**2 * ((1+a*a)*Phi + a*phi))
quad_error = 0.0
for i in range(len(a)):
    for j in range(i):
        r = float(np.clip(rho[i, j], -1.0, 1.0))
        ai, aj = a[i], a[j]
        def integrand(theta):
            sn = np.sin(theta)
            cs = np.cos(theta)
            exponent = -(ai*ai - 2*sn*ai*aj + aj*aj)/(2*cs*cs)
            return np.exp(min(0.0, exponent))/(2*np.pi)
        integral, error = quad(integrand, 0.0, np.arcsin(r),
                               epsabs=2e-13, epsrel=2e-13, limit=200)
        quad_error = max(quad_error, error)
        probability = Phi[i]*Phi[j] + integral
        t = np.sqrt(max(0.0, 1-r*r))
        if t < 1e-12:
            raise RuntimeError("Degenerate correlation requires a limiting formula.")
        phi2 = np.exp(-(ai*ai - 2*r*ai*aj + aj*aj)/(2*t*t))/(2*np.pi*t)
        moment = ((r+ai*aj)*probability
                  + ai*phi[j]*ndtr((ai-r*aj)/t)
                  + aj*phi[i]*ndtr((aj-r*ai)/t)
                  + t*t*phi2)
        second[i, j] = second[j, i] = sd[i]*sd[j]*moment

C = second - np.outer(eta, eta)
C = (C+C.T)/2
mean2 = w["W2"] @ eta + w["b2"]
var2 = np.einsum("ij,jk,ik->i", w["W2"], C, w["W2"])
print("max quadrature error estimate:", quad_error)
print("m2 identity max absolute residual:", np.max(np.abs(mean2-w["m2"])))
print("v2 identity max relative residual:",
      np.max(np.abs(var2-w["v2"])/w["v2"]))

e, Q = np.linalg.eigh(C)
print("hidden covariance eigenvalue range:", e[0], e[-1])
if e[0] <= 0:
    raise RuntimeError("Covariance is not positive definite.")
sqrtC = (Q*np.sqrt(e)) @ Q.T
invSqrtC = (Q/np.sqrt(e)) @ Q.T
D = w["g2"]/np.sqrt(w["v2"])
B = (D[:, None]*w["W2"]) @ sqrtC
L, s, Rt = np.linalg.svd(B, full_matrices=False)
r = int(w["rank"][0])
U = (L[:, :r]*np.sqrt(s[:r])) / D[:, None]
V = (np.sqrt(s[:r])[:, None]*Rt[:r]) @ invSqrtC
b = w["b2"] + w["W2"] @ eta - U @ (V @ eta)
np.savez("/work/answer.npz", U=U, V=V, b=b)
np.savez("/work/analytic_statistics.npz",
         eta=eta, C=C, rho=rho, singular_values=s,
         population_error=np.sum(s[r:]**2)/np.sum(s**2))
print("leading singular values:", s[:20])
print("analytic population relative squared error:",
      np.sum(s[r:]**2)/np.sum(s**2))
print("gate:", w["gate"][0])
print("maximum absolute submitted entries:",
      np.max(np.abs(U)), np.max(np.abs(V)), np.max(np.abs(b)))
