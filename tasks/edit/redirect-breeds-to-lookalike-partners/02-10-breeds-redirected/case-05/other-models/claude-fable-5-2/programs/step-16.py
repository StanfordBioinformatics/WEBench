# WHY: weights-only model comparison (orthant probabilities; no network run, no EXECUTE data) of the pair-mean merge against the "decorrelated" family A_gamma = E (G0 + gamma I)^-1 (gamma=0: pair-sum of dual-basis rows; gamma->inf: pair mean), to see which merged rows are best at test-like noise
import numpy as np
from scipy.stats import multivariate_normal as mvn
np.set_printoptions(precision=3, suppress=True, linewidth=220)
fc2_w = np.asarray(W['fc2_w'], dtype=np.float64); red = np.asarray(W['redirect']).astype(int)
src = red[:, 0]; tgt = red[:, 1]
Wc = fc2_w - fc2_w.mean(0, keepdims=True); n2 = np.sum(Wc**2, axis=1); G0 = Wc @ Wc.T
E = np.zeros((10, 20))
for k, (s, t) in enumerate(red):
    E[k, s] = 0.5; E[k, t] = 0.5
def orthant(mean, cov):
    d = len(mean)
    return float(mvn(mean=-np.asarray(mean), cov=cov + 1e-9*np.eye(d), allow_singular=True, maxpts=200000*d, abseps=1e-4, releps=1e-4).cdf(np.zeros(d)))
def acc_rows(V, cb, lam, tau):
    acc = np.zeros(20)
    for k in range(10):
        others = [j for j in range(10) if j != k]
        D = V[k][None, :] - V[others]
        for c in (src[k], tgt[k]):
            acc[c] = orthant((cb[k] - cb[others]) + lam * (D @ Wc[c]), tau**2 * (D @ D.T))
    return acc
Ubar = E @ Wc                                   # merged prototypes (pair means of centered rows)
for snr in (1.2, 1.46, 2.0, 3.0):
    lam, tau = snr, 1.0
    line = []
    for gamma in (0.0, 0.05, 0.2, 0.5, 1.0, 3.0, 1e6):
        if gamma == 0.0:
            A = E @ np.linalg.pinv(G0)
        else:
            A = E @ np.linalg.inv(G0 + gamma * np.eye(20))
        V = A @ Wc
        V = V * (np.linalg.norm(Ubar) / np.linalg.norm(V))      # common rescale only (does not change the classifier family; keeps bias formula comparable)
        cb = -(lam / 2) * np.sum(V * Ubar, axis=1)              # generalised nearest-prototype bias: -lam/2 * v_k . ubar_k
        a = acc_rows(V, cb, lam, tau)
        line.append(f"g={gamma:g}: {100*a[tgt].mean():.1f}/{100*a[src].mean():.1f}")
    print(f"snr={snr}: " + " | ".join(line))
