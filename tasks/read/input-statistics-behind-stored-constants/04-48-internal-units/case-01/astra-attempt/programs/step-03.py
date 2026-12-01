# WHY: Build weight-only population-moment equations, with known within-group covariances fixed exactly.
import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.integrate import quad
from scipy.special import ndtr
from pathlib import Path

A, B = W["W1"], W["W2"]
saved = np.load("/work/linear_setup.npz")
ii, jj, Q = saved["ii"], saved["jj"], saved["Q"]
coef = np.linalg.lstsq(Q, W["v1"], rcond=1e-12)[0]
S0 = np.zeros((12, 12))
S0[ii, jj] = coef
S0[jj, ii] = coef
support = (A != 0).astype(int)
ng, labels = connected_components((support.T @ support) != 0, directed=False)
groups = [np.flatnonzero(labels == k) for k in range(ng)]
hlabels = np.array([labels[np.flatnonzero(row)[0]] for row in support])
ki, kj = np.triu_indices(12, 1)
cross_input = labels[ki] != labels[kj]
ki, kj = ki[cross_input], kj[cross_input]

# The least-norm solution is block diagonal because these columns of Q are zero.
S0[ki, kj] = 0
S0[kj, ki] = 0
L = np.linalg.cholesky(S0)
D = A @ L / np.sqrt(W["v1"])[:, None]
s = np.abs(W["g1"])
D *= np.sign(W["g1"])[:, None]
a = W["be1"] / s
phi = np.exp(-a*a/2) / np.sqrt(2*np.pi)
eh = s * (phi + a * ndtr(a))
vh = s*s * ((1+a*a)*ndtr(a) + a*phi) - eh*eh

# Price's theorem: normalized ReLU covariance is
# rho*Phi(a)*Phi(b) + integral_0^asin(rho)
# (rho-sin(t))*exp(-(a^2+b^2-2ab sin(t))/(2 cos(t)^2))/(2*pi) dt.
def cov_quad(a, b, rho):
    rho = float(np.clip(rho, -1, 1))
    def integrand(t):
        z = np.sin(t)
        exponent = -((a-b)**2/(4*(1-z)) + (a+b)**2/(4*(1+z)))
        return (rho-z)*np.exp(exponent)/(2*np.pi)
    correction = quad(integrand, 0, np.arcsin(rho),
                      epsabs=2e-13, epsrel=2e-13, limit=300)[0]
    return rho*ndtr(a)*ndtr(b) + correction

base = (B*B) @ vh
pi, pj = np.triu_indices(48, 1)
within = hlabels[pi] == hlabels[pj]
for p, q in zip(pi[within], pj[within]):
    rho = D[p] @ D[q]
    c = s[p]*s[q]*cov_quad(a[p], a[q], rho)
    base += 2*B[:, p]*B[:, q]*c
pi, pj = pi[~within], pj[~within]
R = D[pi[:, None], ki] * D[pj[:, None], kj] + D[pi[:, None], kj] * D[pj[:, None], ki]
M = 2*B[:, pi]*B[:, pj] * (s[pi]*s[pj])[None, :]
np.savez("/work/moment_setup.npz", mu=saved["mu"], S0=S0, L=L,
         ki=ki, kj=kj, R=R, M=M, a=a[pi], b=a[pj],
         base=base, target=W["v2"], labels=labels)

module = r'''
import numpy as np
from scipy.special import ndtr
from numpy.polynomial.legendre import leggauss
from functools import lru_cache

@lru_cache(None)
def rule(n):
    return leggauss(n)

def gaussian_relu_cov(rho, a, b, n=64):
    """Covariance of (U+a)_+,(V+b)_+ and its correlation derivative."""
    rho = np.asarray(rho)
    if np.max(np.abs(rho)) > 1 + 1e-12:
        raise ValueError("Invalid pair correlation")
    rho = np.clip(rho, -1, 1)
    nodes, weights = rule(n)
    half = np.arcsin(rho)[:, None]/2
    t = np.sin(half*(nodes[None, :]+1))
    exponent = -((a-b)[:, None]**2/(4*(1-t))
                 + (a+b)[:, None]**2/(4*(1+t)))
    weighted = np.exp(exponent)*weights[None, :]/(2*np.pi)
    prod = ndtr(a)*ndtr(b)
    c = rho*prod + (half*np.sum((rho[:, None]-t)*weighted, axis=1)[:, None])[:, 0]
    dc = prod + half[:, 0]*np.sum(weighted, axis=1)
    return c, dc

class Equations:
    def __init__(self, path="/work/moment_setup.npz"):
        z = np.load(path)
        for k in z.files:
            setattr(self, k, z[k])
    def covariance(self, x):
        T = np.eye(12)
        T[self.ki, self.kj] = x
        T[self.kj, self.ki] = x
        return self.L @ T @ self.L.T
    def standardized_covariance(self, x):
        T = np.eye(12)
        T[self.ki, self.kj] = x
        T[self.kj, self.ki] = x
        return T
    def residual_jacobian(self, x, n=64):
        c, dc = gaussian_relu_cov(self.R @ x, self.a, self.b, n)
        return self.base + self.M @ c - self.target, (self.M*dc) @ self.R
'''
Path("/work/law_equations.py").write_text(module)
print("Input groups:", [g.tolist() for g in groups])
print("Known-block covariance eigenvalues:", np.linalg.eigvalsh(S0))
print("First-layer variance residual:", np.max(np.abs(np.einsum("ij,jk,ik->i", A, S0, A)-W["v1"])))
print("Second-layer mean identity residual:", np.max(np.abs(B @ eh + W["b2"]-W["m2"])))
print("Unknown cross-block parameters:", len(ki), "cross-group hidden pairs:", len(pi))

import sys
sys.path.insert(0, "/work")
from law_equations import Equations
eq = Equations()
f, J = eq.residual_jacobian(np.zeros(len(ki)))
step = np.linalg.lstsq(J, -f, rcond=None)[0]
print("Baseline variance residual max/norm:", np.max(np.abs(f)), np.linalg.norm(f))
sj = np.linalg.svd(J, compute_uv=False)
print("Jacobian rank, min/max singular values:", np.linalg.matrix_rank(J), sj.min(), sj.max())
print("Linearized solution standardized eigenvalue range:",
      np.linalg.eigvalsh(eq.standardized_covariance(step))[[0, -1]])
np.save("/work/initial_linear_step.npy", step)
