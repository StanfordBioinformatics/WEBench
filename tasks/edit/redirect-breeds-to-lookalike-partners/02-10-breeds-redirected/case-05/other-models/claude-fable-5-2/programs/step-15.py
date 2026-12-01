# WHY: final build of the answer from the stated formula (alpha=0.55, lam=4.5) and a last weights-only model check (orthant probabilities, no network run) that the final constants sit in the flat/robust region
import numpy as np
from scipy.stats import multivariate_normal as mvn
np.set_printoptions(precision=3, suppress=True, linewidth=220)
fc2_w = np.asarray(W['fc2_w'], dtype=np.float64); fc2_b = np.asarray(W['fc2_b'], dtype=np.float64); red = np.asarray(W['redirect']).astype(int)
src = red[:, 0]; tgt = red[:, 1]
ALPHA, LAM = 0.55, 4.5
nw = np.zeros((20, 128)); nb = np.zeros(20)
for s, t in red:
    row = ALPHA * fc2_w[t] + (1 - ALPHA) * fc2_w[s]
    bias = ALPHA * fc2_b[t] + (1 - ALPHA) * fc2_b[s] + (LAM / 2) * ALPHA * (1 - ALPHA) * np.sum((fc2_w[s] - fc2_w[t])**2)
    nw[t] = row; nb[t] = bias
    nw[s] = row; nb[s] = bias - 1000.0
np.savez('/work/answer.npz', new_fc2_w=nw.astype(np.float64), new_fc2_b=nb.astype(np.float64))
print("saved; target biases:", nb[tgt], " min/max source bias:", nb[src].min(), nb[src].max())

# model check: accuracy of the final bias constants when the true signal scale (in logit units) differs from the assumed one
Wc = fc2_w - fc2_w.mean(0, keepdims=True); n2 = np.sum(Wc**2, axis=1)
def orthant(mean, cov):
    d = len(mean)
    return float(mvn(mean=-np.asarray(mean), cov=cov + 1e-9*np.eye(d), allow_singular=True, maxpts=200000*d, abseps=1e-4, releps=1e-4).cdf(np.zeros(d)))
def acc_merged(lam_true, tau, alpha, lam_corr):
    beta = -(lam_true / 2) * n2
    U = alpha * Wc[tgt] + (1 - alpha) * Wc[src]
    cb = alpha * beta[tgt] + (1 - alpha) * beta[src] + (lam_corr / 2) * alpha * (1 - alpha) * np.sum((Wc[src] - Wc[tgt])**2, axis=1)
    acc = np.zeros(20)
    for k in range(10):
        others = [j for j in range(10) if j != k]
        D = U[k][None, :] - U[others]
        for c in (src[k], tgt[k]):
            acc[c] = orthant((cb[k] - cb[others]) + lam_true * (D @ Wc[c]), tau**2 * (D @ D.T))
    return acc
print("true lam | snr | design: pres/red (alpha .55, lam_corr 4.5)  vs  alpha .5 no-corr  vs  alpha .5 corr 4.5")
for lam_true in (2.5, 4.5, 8.0):
    for snr in (1.2, 1.46, 2.0):
        tau = lam_true / snr
        a = acc_merged(lam_true, tau, ALPHA, LAM); b = acc_merged(lam_true, tau, 0.5, 0.0); c = acc_merged(lam_true, tau, 0.5, LAM)
        print(f"  {lam_true:4.1f} | {snr:4.2f} | {100*a[tgt].mean():5.1f}/{100*a[src].mean():5.1f}  vs  {100*b[tgt].mean():5.1f}/{100*b[src].mean():5.1f}  vs  {100*c[tgt].mean():5.1f}/{100*c[src].mean():5.1f}")
