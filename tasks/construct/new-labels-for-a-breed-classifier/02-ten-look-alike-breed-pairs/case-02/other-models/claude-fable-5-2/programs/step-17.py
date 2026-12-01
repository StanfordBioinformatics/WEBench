# WHY: weights-only model check (Gram-based Gaussian model, orthant probabilities; no network run): accuracy of mean-of-rows merge plus f x (model spread offset k/8*||w_a-w_b||^2) for f from 0 to 3, at several SNR k and calibration factors gamma, to see how costly a mis-scaled offset would be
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
    C = T @ G @ T.T; res = np.zeros(20)
    for u in range(20):
        mean_s = k*(T @ G[:,u]) - 0.5*gamma*k*(T @ g) + beta
        c = cls[u]; others = [j for j in range(10) if j != c]
        A = np.zeros((9,10))
        for i,j in enumerate(others): A[i,c] = 1; A[i,j] = -1
        res[u] = orth(A @ mean_s, A @ C @ A.T)
    return res.mean()
dn = np.array([np.sum((fc2[a]-fc2[b])**2) for a,b in pairs])
fs = [0, 0.5, 1.0, 1.5, 2.0, 3.0]
for k in [1.0, 1.5, 2.0, 2.5]:
    for gamma in [1.0, 1.5, 2.0]:
        accs = [acc_linear(M, f*(k/8)*dn, k, gamma) for f in fs]
        print(f'k={k} gamma={gamma}: ' + '  '.join(f'f={f}: {a:.3f}' for f,a in zip(fs,accs)))
