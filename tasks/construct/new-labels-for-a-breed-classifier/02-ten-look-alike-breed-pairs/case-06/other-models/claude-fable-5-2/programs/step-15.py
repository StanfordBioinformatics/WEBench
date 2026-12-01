# WHY: weights-only analysis continued: find the linear 10-class rule minimizing the closed-form pairwise (union-bound) error of the Gaussian prototype model built from fc2 Gram matrix; compare its model accuracy with the pair-mean rules. No network run, no EXECUTE data.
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
P = np.zeros((10, 20))
for c,(a,b) in enumerate(pairs):
    P[c, a] = 0.5; P[c, b] = 0.5
dw2 = np.array([np.sum((fc2_w[a]-fc2_w[b])**2) for a,b in pairs])
K_idx = np.repeat(np.arange(20), 9)
C_idx = cls_of[K_idx]
O_idx = np.concatenate([[cc for cc in range(10) if cc != cls_of[k]] for k in range(20)])

def J_and_grad(theta, kappa, lam):
    A = theta[:200].reshape(10, 20); beta = theta[200:]
    a = A[C_idx] - A[O_idx]                  # (180, 20)
    u = a @ G                                # (180, 20)
    q = np.einsum('ij,ij->i', a, u)
    sd = np.sqrt(lam*kappa*q + 1e-12)
    mu = kappa*u[np.arange(180), K_idx] + beta[C_idx] - beta[O_idx]
    r = mu/sd
    J = norm.cdf(-r).sum()
    dr_dmu = 1.0/sd
    g_r = -norm.pdf(r)
    da = (g_r*dr_dmu)[:, None]*kappa*G[K_idx] + (g_r*(-mu*lam*kappa/sd**3))[:, None]*u
    gA = np.zeros((10, 20)); gb = np.zeros(10)
    np.add.at(gA, C_idx, da); np.add.at(gA, O_idx, -da)
    np.add.at(gb, C_idx, g_r*dr_dmu); np.add.at(gb, O_idx, -g_r*dr_dmu)
    return J, np.concatenate([gA.ravel(), gb])

def acc10(A, beta, kappa, lam):
    accs = []
    VV = A @ G @ A.T; Vp = A @ G
    for k in range(20):
        c = cls_of[k]
        others = [cc for cc in range(10) if cc != c]
        mu = np.array([kappa*(Vp[c, k] - Vp[cc, k]) + beta[c] - beta[cc] for cc in others])
        cov = np.array([[lam*kappa*(VV[c, c] - VV[c, c2] - VV[c1, c] + VV[c1, c2]) for c2 in others] for c1 in others])
        accs.append(multivariate_normal(mean=np.zeros(9), cov=cov + 1e-9*np.eye(9), allow_singular=True, maxpts=20000, abseps=2e-3, releps=2e-3).cdf(mu))
    return np.array(accs)

def mean_rule_beta(kappa, coef):
    return np.array([-(kappa*(G[a, a] + G[b, b])/4) for a, b in pairs]) + coef*kappa*dw2/8

t0 = time.time()
sols = {}
for kappa, lam in [(5.0, 1.0), (5.0, 2.0), (8.0, 1.0), (3.0, 1.0)]:
    th0 = np.concatenate([P.ravel(), mean_rule_beta(kappa, 1.0)])
    J0 = J_and_grad(th0, kappa, lam)[0]
    Jm = J_and_grad(np.concatenate([P.ravel(), mean_rule_beta(kappa, 0.0)]), kappa, lam)[0]
    res = minimize(J_and_grad, th0, args=(kappa, lam), jac=True, method='L-BFGS-B', options={'maxiter': 3000, 'maxfun': 6000})
    A = res.x[:200].reshape(10, 20); beta = res.x[200:]
    sols[(kappa, lam)] = (A, beta)
    np.savez('/work/model_opt_k%g_l%g.npz' % (kappa, lam), A=A, beta=beta)
    a_mean = acc10(P, mean_rule_beta(kappa, 0.0), kappa, lam)
    a_lda = acc10(P, mean_rule_beta(kappa, 1.0), kappa, lam)
    a_opt = acc10(A, beta, kappa, lam)
    print("kappa=%.0f lam=%.0f: union bound J/20: mean %.3f, mean+bias %.3f, optimized %.3f | model acc: mean %.3f, mean+bias %.3f, optimized %.3f  (t=%.0fs)" % (kappa, lam, Jm/20, J0/20, res.fun/20, a_mean.mean(), a_lda.mean(), a_opt.mean(), time.time()-t0))
    if (kappa, lam) == (5.0, 1.0):
        print("  per-breed acc optimized:", a_opt)
        print("  per-breed acc mean+bias:", a_lda)
A, beta = sols[(5.0, 1.0)]
An = A / np.abs(A).max()
print("optimized A (rows=classes, cols=breeds; scaled), kappa=5 lam=1:")
print(An)
