# WHY: weights-only model check (Gram-based Gaussian model, orthant probabilities; no network run): predicted class frequencies and per-class recall of the mean-of-rows merge, with and without the model's second-order 'spread' offset, to judge whether class offsets matter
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
def confusion(T, beta, k, gamma=1.0):
    C = T @ G @ T.T; P = np.zeros((20,10))
    for u in range(20):
        mean_s = k*(T @ G[:,u]) - 0.5*gamma*k*(T @ g) + beta
        for c in range(10):
            others = [j for j in range(10) if j != c]
            A = np.zeros((9,10))
            for i,j in enumerate(others): A[i,c] = 1; A[i,j] = -1
            P[u,c] = orth(A @ mean_s, A @ C @ A.T)
    return P
dn = np.array([np.sum((Wt[a]-Wt[b])**2) for a,b in pairs])
gsum = M @ g * 2
print('per class: ||w_a-w_b||^2', dn); print('per class: g_a+g_b      ', gsum)
for k, gamma in [(1.5,1.0),(2.0,1.0),(2.0,1.5)]:
    for label, beta in [('V1', np.zeros(10)), ('V1+spread', (k/8)*dn), ('V1+half spread', (k/16)*dn)]:
        P = confusion(M, beta, k, gamma)
        acc = P[np.arange(20), cls].mean()
        freq = P.mean(0)
        rec = np.array([P[[a,b], c].mean() for c,(a,b) in enumerate(pairs)])
        print(f'k={k} gamma={gamma} {label:15s} acc {acc:.3f} | predicted class freq {freq} | recall {rec}')
