# WHY: analytic sensitivity check in the Gram-only Gaussian model (no network run): how do the source 20-way rule, max-merge and the mean-of-rows merge behave if source offsets were calibrated for training-time separation gamma*k while test separation is k
import numpy as np
from scipy.stats import multivariate_normal as mvn
np.set_printoptions(precision=3, suppress=True, linewidth=220)
fc2 = np.asarray(W['fc2_w'], dtype=np.float64)
pairs = [(6,8),(13,15),(7,18),(2,4),(12,17),(11,19),(14,16),(3,5),(9,10),(0,1)]
cls = np.zeros(20, int); M = np.zeros((10,20))
for c,(a,b) in enumerate(pairs):
    M[c,a] = M[c,b] = 0.5; cls[a] = cls[b] = c
Wt = fc2 - fc2.mean(0, keepdims=True)
G = Wt @ Wt.T; g = np.diag(G).copy()
def orth(mu, cov):
    d = len(mu); cov = (cov + cov.T)/2 + 1e-10*np.eye(d)
    return float(mvn(mean=-mu, cov=cov, allow_singular=True, maxpts=40000*d, abseps=2e-4, releps=2e-4).cdf(np.zeros(d)))
def acc_linear(T, beta, k, gamma):
    C = T @ G @ T.T; res = np.zeros(20); nc = T.shape[0]
    for u in range(20):
        mean_s = k*(T @ G[:,u]) - 0.5*gamma*k*(T @ g) + beta
        c = cls[u]; others = [j for j in range(nc) if j != c]
        A = np.zeros((nc-1, nc))
        for i,j in enumerate(others): A[i,c] = 1; A[i,j] = -1
        res[u] = orth(A @ mean_s, A @ C @ A.T)
    return res
def acc_source(k, gamma):
    res = np.zeros(20); resm = np.zeros(20)
    for u in range(20):
        mean_z = k*G[:,u] - 0.5*gamma*k*g
        for v in range(20):
            if cls[v] != cls[u]: continue
            others = [j for j in range(20) if j != v]
            A = np.zeros((19,20))
            for i,j in enumerate(others): A[i,v] = 1; A[i,j] = -1
            p = orth(A @ mean_z, A @ G @ A.T); resm[u] += p
            if v == u: res[u] = p
    return res, resm
dn = np.array([np.sum((Wt[a]-Wt[b])**2) for a,b in pairs])
print('centred row norms^2 g:', g)
for k in [1.5, 2.0]:
    for gamma in [1.0, 1.5, 2.0, 3.0]:
        a20, amax = acc_source(k, gamma)
        v1 = acc_linear(M, np.zeros(10), k, gamma)
        v1fix = acc_linear(M, 0.5*(gamma-1)*k*(M @ g), k, gamma)      # offsets re-centred for test (needs gamma,k: not available in reality)
        print(f'k_test={k} gamma={gamma}: source20 {a20.mean():.3f} max-merge {amax.mean():.3f} | V1 {v1.mean():.3f} | V1 with ideal recentring {v1fix.mean():.3f}')
        if gamma in (1.0, 2.0): print('     per-breed V1', v1)
