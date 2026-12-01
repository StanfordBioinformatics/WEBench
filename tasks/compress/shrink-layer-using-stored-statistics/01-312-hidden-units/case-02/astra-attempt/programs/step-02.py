# WHY: Compute population ReLU moments analytically from weight-derived Gaussian
# parameters, then apply a covariance-weighted rank-12 spectral transformation.
# No input examples, network evaluations, or behavioral fitting are used.
import numpy as np
from scipy.special import ndtr
from scipy.integrate import quad
from numpy.polynomial.legendre import leggauss

law = np.load("/work/gaussian_law.npz")
Sigma = law["Sigma"]
A = W["W1"]
g = W["g1"]
beta = W["be1"]
scale = np.abs(g)
t = beta / scale
phi = lambda x: np.exp(-0.5*x*x) / np.sqrt(2*np.pi)
pt = phi(t)
Ft = ndtr(t)

# Marginal analytic moments of rectified normal random variables.
mean_h = scale * (pt + t*Ft)
second_h = scale**2 * ((1+t*t)*Ft + t*pt)
variance_h = second_h - mean_h**2

raw_cov = A @ Sigma @ A.T
rho = raw_cov / np.sqrt(np.outer(np.diag(raw_cov), np.diag(raw_cov)))
rho *= np.outer(np.sign(g), np.sign(g))
rho = np.clip(rho, -1, 1)
ii, jj = np.triu_indices(len(g), k=1)
r = rho[ii, jj]
a, bb = t[ii], t[jj]
angle = np.arcsin(r)
base = Ft[ii] * Ft[jj]

# Plackett's bivariate-normal CDF identity, using rho = sin(theta).
def bvn_cdf(order):
    nodes, weights = leggauss(order)
    integral = np.zeros_like(r)
    for node, weight in zip(nodes, weights):
        theta = 0.5 * angle * (node+1)
        sn, cs = np.sin(theta), np.cos(theta)
        exponent = -(a*a + bb*bb - 2*a*bb*sn) / (2*cs*cs)
        integral += weight * np.exp(np.minimum(exponent, 0.0))
    return base + angle * integral / (4*np.pi)

cdf128 = bvn_cdf(128)
cdf = bvn_cdf(256)
delta = np.abs(cdf-cdf128)
refine = np.flatnonzero(delta > 2e-12)
print("Off-diagonal correlation range:", r.min(), r.max())
print("CDF quadrature max change:", delta.max(), "refined pairs:", len(refine))
for k in refine:
    ak, bk, end = a[k], bb[k], angle[k]
    def integrand(theta):
        sn, cs = np.sin(theta), np.cos(theta)
        return np.exp(min(0.0, -(ak*ak+bk*bk-2*ak*bk*sn)/(2*cs*cs)))
    integral = quad(integrand, 0, end, epsabs=2e-13,
                    epsrel=2e-13, limit=150)[0]
    cdf[k] = base[k] + integral/(2*np.pi)

near_pos = r > 1-1e-14
near_neg = r < -1+1e-14
cdf[near_pos] = ndtr(np.minimum(a[near_pos], bb[near_pos]))
cdf[near_neg] = np.maximum(ndtr(a[near_neg])+ndtr(bb[near_neg])-1, 0)
cdf = np.maximum(np.maximum(Ft[ii]+Ft[jj]-1, 0),
                 np.minimum(cdf, np.minimum(Ft[ii], Ft[jj])))

den = np.sqrt(np.maximum(1-r*r, 1e-30))
cross = (
    (a*bb+r)*cdf
    + a*phi(bb)*ndtr((a-r*bb)/den)
    + bb*phi(a)*ndtr((bb-r*a)/den)
    + den*phi(a)*phi((bb-r*a)/den)
)
cross *= scale[ii]*scale[jj]
C = np.diag(variance_h)
C[ii, jj] = cross - mean_h[ii]*mean_h[jj]
C[jj, ii] = C[ii, jj]
C = (C+C.T)/2

moment_m2 = W["W2"] @ mean_h + W["b2"]
cov_z2 = W["W2"] @ C @ W["W2"].T
print("m2 max absolute consistency error:",
      np.max(np.abs(moment_m2-W["m2"])))
print("v2 max relative consistency error:",
      np.max(np.abs(np.diag(cov_z2)-W["v2"])/W["v2"]))
print("Hidden covariance minimum eigenvalue:", np.linalg.eigvalsh(C)[0])

D = W["g2"] / np.sqrt(W["v2"])
cov_y = D[:, None] * cov_z2 * D[None, :]
eigenvalues, eigenvectors = np.linalg.eigh((cov_y+cov_y.T)/2)
order = np.argsort(eigenvalues)[::-1]
eigenvalues, eigenvectors = eigenvalues[order], eigenvectors[:, order]
rank = int(W["rank"][0])
P = eigenvectors[:, :rank]
U = P / D[:, None]
V = P.T @ (D[:, None]*W["W2"])
b = W["b2"] + W["W2"]@mean_h - U@(V@mean_h)

print("Leading output covariance eigenvalues:", eigenvalues[:20])
print("Population relative squared error:",
      eigenvalues[rank:].sum()/eigenvalues.sum())
print("Gate:", float(W["gate"][0]))
print("Factor/bias max magnitudes:", np.max(np.abs(U)),
      np.max(np.abs(V)), np.max(np.abs(b)))
np.savez("/work/analytic_moments.npz", mean_h=mean_h, C=C,
         cov_y=cov_y, eigenvalues=eigenvalues, eigenvectors=eigenvectors)
np.savez("/work/answer.npz", U=np.asarray(U, dtype=np.float64),
         V=np.asarray(V, dtype=np.float64), b=np.asarray(b, dtype=np.float64))
