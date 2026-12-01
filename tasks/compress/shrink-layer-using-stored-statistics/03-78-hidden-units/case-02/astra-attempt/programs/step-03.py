# WHY: Compute analytic Gaussian ReLU moments and verify them against the supplied second-layer population moments.
import numpy as np
from scipy.special import ndtr
from scipy.integrate import quad

w = np.load("/work/source_weights.npz")
law = np.load("/work/gaussian_law.npz")
R = law["R"]
sigma = np.abs(w["g1"])
mean = w["be1"]
a = mean / sigma
phi = np.exp(-0.5*a*a) / np.sqrt(2*np.pi)
Phi = ndtr(a)
mh = sigma * (phi + a*Phi)
C = np.zeros((78,78))
np.fill_diagonal(C, (sigma*sigma + mean*mean)*Phi + mean*sigma*phi - mh*mh)
max_quad_error = 0.0

for i in range(78):
    for j in range(i):
        rho = float(np.clip(R[i,j] * np.sign(w["g1"][i]*w["g1"][j]), -1, 1))
        ai, aj = float(a[i]), float(a[j])
        def integrand(theta):
            s, c = np.sin(theta), np.cos(theta)
            # Equivalent nonnegative form of ai^2 - 2*ai*aj*sin(theta) + aj^2.
            q = (ai-aj*s)**2 + (aj*c)**2
            return np.exp(-q/(2*c*c)) / (2*np.pi)
        correction, err = quad(integrand, 0.0, np.arcsin(rho),
                               epsabs=2e-14, epsrel=2e-13, limit=200)
        max_quad_error = max(max_quad_error, err)
        p = Phi[i]*Phi[j] + correction
        s2 = 1-rho*rho
        s = np.sqrt(s2)
        bivar_density = np.exp(-((ai-rho*aj)**2/s2 + aj*aj)/2)/(2*np.pi*s)
        second = sigma[i]*sigma[j] * (
            (ai*aj+rho)*p
            + ai*phi[j]*ndtr((ai-rho*aj)/s)
            + aj*phi[i]*ndtr((aj-rho*ai)/s)
            + s2*bivar_density
        )
        C[i,j] = C[j,i] = second - mh[i]*mh[j]

m2_analytic = w["W2"] @ mh + w["b2"]
Cz = w["W2"] @ C @ w["W2"].T
v2_analytic = np.diag(Cz)
print("maximum quadrature error estimate:", max_quad_error)
print("m2 max absolute discrepancy:", np.max(np.abs(m2_analytic-w["m2"])))
print("v2 max relative discrepancy:", np.max(np.abs(v2_analytic/w["v2"]-1)))
print("hidden covariance eigenvalues:", np.linalg.eigvalsh(C))
print("total output population variance:", np.sum(w["g2"]**2))
np.savez("/work/hidden_moments.npz", mean=mh, covariance=C)
