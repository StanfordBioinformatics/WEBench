# WHY: (1) verify the formula Cov[(X-a)^+,(Y-b)^+] = rho Q(a)Q(b) + int_0^asin(rho) (rho - sin t)/(2 pi) exp(-(a^2-2ab sin t+b^2)/(2 cos^2 t)) dt for a standard bivariate normal against an independent 1-D integral at generic parameters (pure math); (2) recover Sigma from the task's equations v1 = diag(W1 Sigma W1^T), v2 = diag(W2 Cov(h) W2^T) by nonlinear least squares on these weight-only equations
import numpy as np, time
from scipy.special import erfc
from scipy.integrate import quad
from scipy.optimize import least_squares

A = {k: np.asarray(W[k], dtype=np.float64) for k in W}
W1, b1, m1, v1, g1, be1 = [A[k] for k in ['W1', 'b1', 'm1', 'v1', 'g1', 'be1']]
W2, b2, m2, v2, g2, be2 = [A[k] for k in ['W2', 'b2', 'm2', 'v2', 'g2', 'be2']]
n1, n0 = W1.shape
SQ2PI = np.sqrt(2 * np.pi)
phi = lambda x: np.exp(-0.5 * x * x) / SQ2PI
Q = lambda x: 0.5 * erfc(x / np.sqrt(2))
mrelu = lambda a: phi(a) - a * Q(a)                      # E[(X-a)^+]
vrelu = lambda a: (1 + a * a) * Q(a) - a * phi(a) - mrelu(a) ** 2   # Var[(X-a)^+]

def gl(K):
    x, w = np.polynomial.legendre.leggauss(K)
    return 0.5 * (x + 1), 0.5 * w

def cov_formula(ai, ak, rho, K):
    # elementwise over arrays ai, ak, rho (1-D)
    xg, wg = gl(K)
    rho = np.clip(rho, -1.0, 1.0)
    tm = np.arcsin(rho)
    th = tm[:, None] * xg[None, :]
    s = np.sin(th); c2 = np.cos(th) ** 2
    ai_ = ai[:, None]; ak_ = ak[:, None]
    f = (rho[:, None] - s) * np.exp(-(ai_ * ai_ + ak_ * ak_ - 2 * ai_ * ak_ * s) / (2 * c2))
    return rho * Q(ai) * Q(ak) + tm * (f @ wg) / (2 * np.pi)

# ---- (1) generic math check
def cov_ref(a, b, rho):
    s = np.sqrt(1 - rho * rho)
    f = lambda x: (x - a) * phi(x) * s * mrelu((b - rho * x) / s)
    val, err = quad(f, a, a + 14, epsabs=1e-14, epsrel=1e-14, limit=400)
    return val - mrelu(a) * mrelu(b)
tests = [(0.3, -0.5, 0.4), (1.2, 0.7, -0.6), (-0.7, 1.4, 0.95), (0.1, 0.2, -0.97), (0.0, 0.0, 0.5), (1.0, -0.3, 0.999), (0.5, 0.6, -0.999), (0.9, 0.9, 0.9999)]
ta = np.array([t[0] for t in tests]); tb = np.array([t[1] for t in tests]); tr = np.array([t[2] for t in tests])
c96 = cov_formula(ta, tb, tr, 96); c400 = cov_formula(ta, tb, tr, 400)
for t, x96, x400 in zip(tests, c96, c400):
    print(t, "formula K=96: %.14f  K=400: %.14f  ref: %.14f" % (x96, x400, cov_ref(*t)))
# rho=1 diagonal check
print("diag check (rho=1):", cov_formula(np.array([0.0, 0.8]), np.array([0.0, 0.8]), np.array([1.0, 1.0]), 400), vrelu(np.array([0.0, 0.8])))

# ---- (2) recover Sigma
iu, ku = np.triu_indices(n1, 1)
P = W2[:, iu] * W2[:, ku]            # (96, 1128)
W2sq = W2 ** 2
tril = np.tril_indices(n0)

def moments(L, K):
    B = W1 @ L
    S = B @ B.T
    d = np.diag(S).copy()
    rho = S[iu, ku] / np.sqrt(d[iu] * d[ku])
    sig = g1 * np.sqrt(d / v1)       # all g1 > 0
    a = -be1 / sig
    coff = sig[iu] * sig[ku] * cov_formula(a[iu], a[ku], rho, K)
    cdiag = sig ** 2 * vrelu(a)
    v2p = W2sq @ cdiag + 2 * (P @ coff)
    return d, v2p, cdiag, coff

def resid(p, K=96):
    L = np.zeros((n0, n0)); L[tril] = p
    d, v2p, _, _ = moments(L, K)
    return np.concatenate([d / v1 - 1, v2p / v2 - 1])

alpha = np.sum(v1 * np.sum(W1 ** 2, 1)) / np.sum(np.sum(W1 ** 2, 1) ** 2)
print("alpha init:", alpha)
best = None
rng = np.random.default_rng(0)
for trial in range(4):
    L0 = np.sqrt(alpha) * np.eye(n0)
    if trial > 0:
        L0 = L0 + 0.3 * np.sqrt(alpha) * np.tril(rng.standard_normal((n0, n0)))
    p0 = L0[tril]
    t0 = time.time()
    r = least_squares(resid, p0, method='lm', ftol=1e-15, xtol=1e-15, gtol=1e-15, max_nfev=40000)
    print("trial", trial, "nfev", r.nfev, "status", r.status, "cost", r.cost, "max|res|", np.abs(r.fun).max(), "time %.1f" % (time.time() - t0))
    if best is None or r.cost < best.cost:
        best = r
    if np.abs(r.fun).max() < 1e-7:
        break

p = best.x
for it in range(3):   # polish
    r = least_squares(resid, p, method='lm', ftol=1e-15, xtol=1e-15, gtol=1e-15, max_nfev=4000)
    p = r.x
    print("polish", it, "cost", r.cost, "max|res|", np.abs(r.fun).max())
L = np.zeros((n0, n0)); L[tril] = p
Sigma = L @ L.T
rr = resid(p, K=400)
print("final residuals with K=400: max|res v1| %.3e  max|res v2| %.3e" % (np.abs(rr[:n1]).max(), np.abs(rr[n1:]).max()))
print("eig Sigma:", np.linalg.eigvalsh(Sigma))
print("Sigma diag:", np.diag(Sigma))
J = r.jac
print("Jacobian singular values (max, min):", np.linalg.svd(J, compute_uv=False)[[0, -1]])
np.save('/work/Sigma.npy', Sigma)
np.save('/work/L.npy', L)
