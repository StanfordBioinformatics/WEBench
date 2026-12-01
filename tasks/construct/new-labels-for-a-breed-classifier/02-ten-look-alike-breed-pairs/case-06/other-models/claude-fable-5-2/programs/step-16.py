# WHY: robustness analysis of pre-specified designs: evaluate pair-mean rule, pair-mean + 0.75|dw|^2 bias (weights-only design), and model-optimal rules under an alternative Gaussian model whose covariance is the probe-measured logit covariance (analysis/comparison only; nothing here is written to the answer)
import numpy as np, time
from scipy.stats import multivariate_normal, norm
from scipy.optimize import minimize
np.set_printoptions(precision=2, suppress=True, linewidth=230)
fc2_w = np.asarray(W['fc2_w'])
pairs = [(10,11),(5,6),(14,19),(15,17),(3,4),(0,1),(16,18),(8,9),(12,13),(2,7)]
cls_of = np.zeros(20, int)
for c,(a,b) in enumerate(pairs):
    cls_of[a] = c; cls_of[b] = c
Wc = fc2_w - fc2_w.mean(0, keepdims=True)
G = Wc @ Wc.T
P = np.zeros((10, 20)); E = np.zeros((10, 20))
for c,(a,b) in enumerate(pairs):
    P[c, a] = 0.5; P[c, b] = 0.5; E[c, a] = 1; E[c, b] = -1
dw2 = np.array([np.sum((fc2_w[a]-fc2_w[b])**2) for a,b in pairs])
Z = np.concatenate([np.load('/work/pass_%d.npz' % p)['source__outputs'] for p in range(2, 8)], 0)
Zc = Z - Z.mean(1, keepdims=True)
Sp = np.cov(Zc.T)
K_idx = np.repeat(np.arange(20), 9)
C_idx = cls_of[K_idx]
O_idx = np.concatenate([[cc for cc in range(10) if cc != cls_of[k]] for k in range(20)])

def model(S, scale, lam):
    M = scale*(S - np.diag(S)[:, None]/2)     # M[:,k] = mean logit vector for breed k (column k)
    C = lam*scale*S
    return M, C

def J_and_grad(theta, M, C):
    A = theta[:200].reshape(10, 20); beta = theta[200:]
    a = A[C_idx] - A[O_idx]
    u = a @ C
    q = np.einsum('ij,ij->i', a, u)
    sd = np.sqrt(q + 1e-12)
    Mk = M[:, K_idx].T                         # (180, 20)
    mu = np.einsum('ij,ij->i', a, Mk) + beta[C_idx] - beta[O_idx]
    r = mu/sd
    J = norm.cdf(-r).sum()
    g_r = -norm.pdf(r)
    da = (g_r/sd)[:, None]*Mk + (g_r*(-mu/sd**3))[:, None]*u
    gA = np.zeros((10, 20)); gb = np.zeros(10)
    np.add.at(gA, C_idx, da); np.add.at(gA, O_idx, -da)
    np.add.at(gb, C_idx, g_r/sd); np.add.at(gb, O_idx, -g_r/sd)
    return J, np.concatenate([gA.ravel(), gb])

def mvn(mu, cov):
    n = len(mu)
    return multivariate_normal(mean=np.zeros(n), cov=cov + 1e-8*np.eye(n), allow_singular=True, maxpts=20000, abseps=2e-3, releps=2e-3).cdf(mu)

def acc10(A, beta, M, C):
    accs = []
    for k in range(20):
        c = cls_of[k]
        others = [cc for cc in range(10) if cc != c]
        Dm = A[c][None, :] - A[others]
        mu = Dm @ M[:, k] + beta[c] - beta[others]
        accs.append(mvn(mu, Dm @ C @ Dm.T))
    return np.array(accs)

def acc20(M, C):
    accs = []
    for k in range(20):
        others = [j for j in range(20) if j != k]
        Dm = np.zeros((19, 20)); Dm[:, k] = 1
        Dm[np.arange(19), others] -= 1
        accs.append(mvn(Dm @ M[:, k], Dm @ C @ Dm.T))
    return np.array(accs)

t0 = time.time()
b_iso = 0.75*dw2                      # weights-only design bias (kappa = 6)
print("design bias 0.75|dw|^2:", b_iso)
print("probe-model LDA bias per unit scale Var_p(D)/8:", np.einsum('ij,jk,ik->i', E, Sp, E)/8)
for name, S, settings in [("isotropic G", G, [(5.0, 1.0), (8.0, 1.0), (5.0, 2.0)]), ("probe-cov S", Sp, [(0.4, 1.0), (0.6, 1.0), (0.9, 1.0), (0.6, 2.0)])]:
    for scale, lam in settings:
        M, C = model(S, scale, lam)
        b_lda = scale*np.einsum('ij,jk,ik->i', E, S, E)/8
        res = minimize(J_and_grad, np.concatenate([P.ravel(), b_lda]), args=(M, C), jac=True, method='L-BFGS-B', options={'maxiter': 3000, 'maxfun': 6000})
        Ao = res.x[:200].reshape(10, 20); bo = res.x[200:]
        out = [acc10(P, np.zeros(10), M, C).mean(), acc10(P, b_iso, M, C).mean(), acc10(P, 0.5*b_iso/0.75, M, C).mean(), acc10(P, 1.0*b_iso/0.75, M, C).mean(), acc10(P, b_lda, M, C).mean(), acc10(Ao, bo, M, C).mean()]
        a20 = acc20(M, C).mean()
        print("%s scale=%.1f lam=%.0f | 20-way %.3f | 10-way: mean %.3f, mean+0.75|dw|^2 %.3f, mean+0.5|dw|^2 %.3f, mean+1.0|dw|^2 %.3f, mean+own-model LDA bias %.3f, model-optimal %.3f  (t=%.0fs)" % (name, scale, lam, a20, *out, time.time()-t0))
        if name.startswith("probe") and (scale, lam) == (0.6, 1.0):
            print("   per-breed mean rule      :", acc10(P, np.zeros(10), M, C))
            print("   per-breed mean+0.75|dw|^2:", acc10(P, b_iso, M, C))
            print("   per-breed model-optimal  :", acc10(Ao, bo, M, C))
            print("   model-optimal A (scaled):"); print(Ao/np.abs(Ao).max())
