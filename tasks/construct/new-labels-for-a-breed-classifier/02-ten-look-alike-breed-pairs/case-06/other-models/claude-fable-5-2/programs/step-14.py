# WHY: weights-only numerical analysis of a Gaussian prototype model implied by fc2 (LDA duality): compare model accuracy of pair-mean rule, pair-mean + |dw|^2 bias, at several scale settings. No network is run and no EXECUTE data is used.
import numpy as np
from scipy.stats import multivariate_normal, norm
np.set_printoptions(precision=3, suppress=True, linewidth=220)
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

def orthant(mu, cov):
    # P(d_i > 0 for all i) for d ~ N(mu, cov)
    n = len(mu)
    cov = cov + 1e-9*np.eye(n)
    return multivariate_normal(mean=np.zeros(n), cov=cov, allow_singular=True).cdf(mu)

def acc20(kappa, lam):
    # model: x|k ~ N(kappa*w_k, lam*kappa*I); source logit_j = w_j.x - kappa|w_j|^2/2 ; accuracy of argmax
    accs = []
    for k in range(20):
        others = [j for j in range(20) if j != k]
        Dm = np.zeros((19, 20))
        for i, j in enumerate(others):
            Dm[i, k] = 1; Dm[i, j] = -1
        mean_z = kappa*G[:, k] - kappa*np.diag(G)/2
        mu = Dm @ mean_z
        cov = lam*kappa * Dm @ G @ Dm.T
        accs.append(orthant(mu, cov))
    return np.array(accs)

def acc10(A, beta, kappa, lam):
    # candidate scores s = A (z~ + kappa*diag(G)/2) + beta in model coordinates: s_c = v_c.x + beta_c with v = A Wc
    accs = []
    VV = A @ G @ A.T            # v_c.v_c'
    Vp = A @ G                  # v_c . w_k  (10 x 20)
    for k in range(20):
        c = cls_of[k]
        others = [cc for cc in range(10) if cc != c]
        mu = np.array([kappa*(Vp[c, k] - Vp[cc, k]) + beta[c] - beta[cc] for cc in others])
        cov = np.array([[lam*kappa*(VV[c, c] - VV[c, c2] - VV[c1, c] + VV[c1, c2]) for c2 in others] for c1 in others])
        accs.append(orthant(mu, cov))
    return np.array(accs)

def mean_rule_beta(kappa, coef):
    # pair-mean of source offsets (-kappa|w|^2/2) plus coef*kappa*|dw|^2/8
    return np.array([-(kappa*(G[a, a] + G[b, b])/4) for a, b in pairs]) + coef*kappa*dw2/8

for kappa in [3.0, 5.0, 8.0]:
    for lam in [1.0, 2.0]:
        a20 = acc20(kappa, lam)
        res = []
        for coef in [0.0, 0.5, 1.0, 1.5]:
            res.append(acc10(P, mean_rule_beta(kappa, coef), kappa, lam).mean())
        print("kappa=%.1f lam=%.1f  model 20-way acc=%.3f | 10-way: mean rule %.3f, +0.5*LDA bias %.3f, +1.0*LDA bias %.3f, +1.5*LDA bias %.3f" % (kappa, lam, a20.mean(), *res))
kappa, lam = 5.0, 1.0
print("per-breed 10-way acc, mean rule      :", acc10(P, mean_rule_beta(kappa, 0.0), kappa, lam))
print("per-breed 10-way acc, mean+LDA bias  :", acc10(P, mean_rule_beta(kappa, 1.0), kappa, lam))
print("per-breed 20-way acc                 :", acc20(kappa, lam))
