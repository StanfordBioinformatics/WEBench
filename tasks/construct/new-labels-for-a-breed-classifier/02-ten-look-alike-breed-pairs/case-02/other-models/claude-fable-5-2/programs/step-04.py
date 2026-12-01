# WHY: headroom check in the Gram-only Gaussian model: minimise a closed-form pairwise-error bound (function of fc2 Gram + SNR parameter only; no network run, no examples) over a general linear merge (T,beta), then evaluate exact model accuracy, to see whether the plain mean-of-rows merge is near the best linear machine in this model
import numpy as np, time
from scipy.stats import multivariate_normal as mvn, norm
from scipy.optimize import minimize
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
def acc_linear(T, beta, k, gamma=1.0):
    C = T @ G @ T.T; res = np.zeros(20)
    for u in range(20):
        mean_s = k*(T @ G[:,u]) - 0.5*gamma*k*(T @ g) + beta
        c = cls[u]; others = [j for j in range(10) if j != c]
        A = np.zeros((9,10))
        for i,j in enumerate(others): A[i,c] = 1; A[i,j] = -1
        res[u] = orth(A @ mean_s, A @ C @ A.T)
    return res
mask = np.ones((20,10), bool); mask[np.arange(20), cls] = False
def J(T, beta, k):
    mu = k*(T @ G) - 0.5*k*(T @ g)[:,None] + beta[:,None]      # 10 x 20
    Q = T @ G @ T.T; dq = np.diag(Q)
    S = dq[:,None] + dq[None,:] - 2*Q                           # 10 x 10
    own = mu[cls, np.arange(20)]                                # 20
    diff = own[:,None] - mu.T                                   # 20 x 10
    sd = np.sqrt(np.maximum(S[cls,:], 1e-12))                   # 20 x 10
    return float(norm.cdf(-diff[mask]/sd[mask]).sum())/20.0
def fit(k, free_beta=True):
    x0 = np.concatenate([M.ravel(), np.zeros(10)])
    def f(x):
        T = x[:200].reshape(10,20); beta = x[200:] if free_beta else np.zeros(10)
        return J(T, beta, k)
    r = minimize(f, x0, method='L-BFGS-B', options={'maxiter':300, 'maxfun':150000})
    T = r.x[:200].reshape(10,20); beta = r.x[200:] if free_beta else np.zeros(10)
    return T, beta, r.fun
dn = np.array([np.sum((Wt[a]-Wt[b])**2) for a,b in pairs])
t0 = time.time()
for k in [1.5, 2.0, 2.5]:
    v1 = acc_linear(M, np.zeros(10), k).mean(); v1s = acc_linear(M, (k/8)*dn, k).mean()
    print(f'k={k}: V1 acc {v1:.3f} (J={J(M,np.zeros(10),k):.3f}) | V1+spread acc {v1s:.3f} (J={J(M,(k/8)*dn,k):.3f})')
    for fb in [True, False]:
        T, beta, val = fit(k, fb)
        a = acc_linear(T, beta, k)
        print(f'   optimised general T, free_beta={fb}: J={val:.3f} acc {a.mean():.3f}   time {time.time()-t0:.1f}s')
        if k == 2.0:
            Tn = T - T.mean(0, keepdims=True)           # remove the common row (invariance)
            sc = np.mean([Tn[c,a] + Tn[c,b] for c,(a,b) in enumerate(pairs)])
            print('   normalised T (x0.5 pair weight), rows=classes:'); print(Tn/sc)
            print('   beta', (beta-beta.mean())/sc)
            np.save(f'/work/Topt_k2_fb{int(fb)}.npy', Tn/sc); np.save(f'/work/bopt_k2_fb{int(fb)}.npy', (beta-beta.mean())/sc)
