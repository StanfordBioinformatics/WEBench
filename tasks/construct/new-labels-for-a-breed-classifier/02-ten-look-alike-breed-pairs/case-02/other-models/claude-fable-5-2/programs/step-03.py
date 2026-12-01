# WHY: analytic model-world comparison of closed-form merge designs. Model (stated assumption, built from fc2 Gram only): breed-u features = k*centred row u + unit isotropic noise; source logits calibrated. Accuracy = Gaussian orthant probabilities (scipy mvn cdf). No network run, nothing fitted.
import numpy as np, time
from scipy.stats import multivariate_normal as mvn
np.set_printoptions(precision=3, suppress=True, linewidth=220)
fc2 = np.asarray(W['fc2_w'], dtype=np.float64)
pairs = [(6,8),(13,15),(7,18),(2,4),(12,17),(11,19),(14,16),(3,5),(9,10),(0,1)]
cls = np.zeros(20, int); M = np.zeros((10,20))
for c,(a,b) in enumerate(pairs):
    M[c,a] = M[c,b] = 0.5; cls[a] = cls[b] = c
Wt = fc2 - fc2.mean(0, keepdims=True)
G = Wt @ Wt.T; g = np.diag(G).copy()
Y = 2*M
rng = np.random.default_rng(0)
def orth(mu, cov):
    # P(all components of N(mu,cov) > 0)
    d = len(mu)
    cov = (cov + cov.T)/2 + 1e-10*np.eye(d)
    return float(mvn(mean=-mu, cov=cov, allow_singular=True, maxpts=40000*d, abseps=2e-4, releps=2e-4).cdf(np.zeros(d)))
def acc_linear(T, beta, k):
    # scores s = T z + beta, z = Wt x - (k/2) g, x = k*wt_u + noise
    C = T @ G @ T.T
    res = np.zeros(20)
    for u in range(20):
        mean_s = k*(T @ G[:,u]) - 0.5*k*(T @ g) + beta
        c = cls[u]; others = [j for j in range(T.shape[0]) if j != c]
        A = np.zeros((len(others), T.shape[0]))
        for i,j in enumerate(others): A[i,c] = 1; A[i,j] = -1
        res[u] = orth(A @ mean_s, A @ C @ A.T)
    return res
def acc_source20(k):
    res = np.zeros(20); resm = np.zeros(20)
    for u in range(20):
        mean_z = k*G[:,u] - 0.5*k*g
        for v in range(20):
            if cls[v] != cls[u]: continue
            others = [j for j in range(20) if j != v]
            A = np.zeros((19,20))
            for i,j in enumerate(others): A[i,v] = 1; A[i,j] = -1
            p = orth(A @ mean_z, A @ G @ A.T)
            resm[u] += p
            if v == u: res[u] = p
    return res, resm
dn = np.array([np.sum((Wt[a]-Wt[b])**2) for a,b in pairs])
t0 = time.time()
for k in [1.5, 2.0, 2.5, 3.0, 4.0]:
    a20, amax = acc_source20(k)
    line = f'k={k}: source 20-way {a20.mean():.3f} | max-merge {amax.mean():.3f}'
    v1 = acc_linear(M, np.zeros(10), k)
    v1s = acc_linear(M, (k/8)*dn, k)
    line += f' | V1 {v1.mean():.3f} | V1+spread {v1s.mean():.3f}'
    print(line)
    for lam in [0.5, 1.0, 2.0, 4.0, 8.0]:
        T = Y @ np.linalg.inv(G + lam*np.eye(20))
        r0 = acc_linear(T, np.zeros(10), k)
        r1 = acc_linear(T, 0.5*k*(T @ g), k)
        print(f'      ridge lam={lam}: beta=0 {r0.mean():.3f} | LS-centred {r1.mean():.3f}')
    print('   per-breed V1      ', v1)
    print('   per-breed max-mrg ', amax)
    print('   time', time.time()-t0)
