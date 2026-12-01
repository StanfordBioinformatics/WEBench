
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
