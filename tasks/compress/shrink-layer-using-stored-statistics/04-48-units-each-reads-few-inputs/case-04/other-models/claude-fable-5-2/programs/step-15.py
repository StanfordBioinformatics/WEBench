# WHY: global-uniqueness check of the recovered law: re-solve the task's equations v1 = diag(W1 Sigma W1^T), v2 = diag(W2 Cov(h) W2^T) from random positive-definite starts (weights-only objective) and compare with the saved Sigma
import numpy as np, time
from scipy.special import erfc
from scipy.optimize import least_squares

A = {k: np.asarray(W[k], dtype=np.float64) for k in W}
W1, b1, m1, v1, g1, be1 = [A[k] for k in ['W1', 'b1', 'm1', 'v1', 'g1', 'be1']]
W2, b2, m2, v2, g2, be2 = [A[k] for k in ['W2', 'b2', 'm2', 'v2', 'g2', 'be2']]
n1, n0 = W1.shape
Sigma_ref = np.load('/work/Sigma.npy')
SQ2PI = np.sqrt(2 * np.pi)
phi = lambda x: np.exp(-0.5 * x * x) / SQ2PI
Q = lambda x: 0.5 * erfc(x / np.sqrt(2))
mrelu = lambda a: phi(a) - a * Q(a)
vrelu = lambda a: (1 + a * a) * Q(a) - a * phi(a) - mrelu(a) ** 2
K = 64
x_, w_ = np.polynomial.legendre.leggauss(K); xg = 0.5 * (x_ + 1); wg = 0.5 * w_
iu, ku = np.triu_indices(n1, 1)
P = W2[:, iu] * W2[:, ku]
W2sq = W2 ** 2
tril = np.tril_indices(n0)

def resid(p):
    L = np.zeros((n0, n0)); L[tril] = p
    B = W1 @ L
    S = B @ B.T
    d = np.diag(S).copy()
    rho = np.clip(S[iu, ku] / np.sqrt(d[iu] * d[ku]), -1.0, 1.0)
    sig = g1 * np.sqrt(d / v1)
    a = -be1 / sig
    ai = a[iu][:, None]; ak = a[ku][:, None]
    tm = np.arcsin(rho)
    th = tm[:, None] * xg[None, :]
    s = np.sin(th); c2 = np.cos(th) ** 2
    f = (rho[:, None] - s) * np.exp(-(ai * ai + ak * ak - 2 * ai * ak * s) / (2 * c2))
    cov = rho * Q(a[iu]) * Q(a[ku]) + tm * (f @ wg) / (2 * np.pi)
    v2p = W2sq @ (sig ** 2 * vrelu(a)) + 2 * (P @ (sig[iu] * sig[ku] * cov))
    return np.concatenate([d / v1 - 1, v2p / v2 - 1])

alpha = np.sum(v1 * np.sum(W1 ** 2, 1)) / np.sum(np.sum(W1 ** 2, 1) ** 2)
rng = np.random.default_rng(777)
T0 = time.time()
for trial in range(3):
    if time.time() - T0 > 330:
        break
    G = rng.standard_normal((n0, n0 + 4))
    S0 = alpha * (G @ G.T) / (n0 + 4)            # random Wishart-type PD start
    L0 = np.linalg.cholesky(S0)
    t0 = time.time()
    r = least_squares(resid, L0[tril], method='lm', ftol=1e-15, xtol=1e-15, gtol=1e-15, max_nfev=30000)
    L = np.zeros((n0, n0)); L[tril] = r.x
    Sg = L @ L.T
    print("trial %d: start dist to ref %.3f, cost %.3e, max|res| %.3e, max|Sigma-Sigma_ref| %.3e, nfev %d, time %.1f s"
          % (trial, np.abs(S0 - Sigma_ref).max(), r.cost, np.abs(r.fun).max(), np.abs(Sg - Sigma_ref).max(), r.nfev, time.time() - t0))
