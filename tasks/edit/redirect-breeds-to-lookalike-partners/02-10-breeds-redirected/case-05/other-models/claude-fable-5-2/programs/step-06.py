# WHY: (1) per-breed weights-only model check of the intended design (tilted pair mean + dissimilarity bias term) vs plain pair mean; (2) write candidate files in the answer format by the stated analytic formula
import numpy as np
from scipy.stats import multivariate_normal as mvn
np.set_printoptions(precision=1, suppress=True, linewidth=220)
fc2_w = np.asarray(W['fc2_w'], dtype=np.float64); fc2_b = np.asarray(W['fc2_b'], dtype=np.float64); red = np.asarray(W['redirect']).astype(int)
names = ["Bengal","Birman","Bombay","BritSH","EgMau","Ragdoll","AmBull","PitBull","Basset","Beagle","Cocker","Setter","Havan","Keesh","Leonb","MinPin","Newf","Pomer","Pug","Yorkie"]
Wc = fc2_w - fc2_w.mean(0, keepdims=True); n2 = np.sum(Wc**2, axis=1)
src = red[:, 0]; tgt = red[:, 1]

def orthant(mean, cov):
    d = len(mean)
    return float(mvn(mean=-np.asarray(mean), cov=cov + 1e-9*np.eye(d), allow_singular=True, maxpts=200000*d, abseps=1e-4, releps=1e-4).cdf(np.zeros(d)))

def acc_merged(lam, tau, alpha, lam_corr):
    beta = -(lam / 2) * n2
    U = alpha * Wc[tgt] + (1 - alpha) * Wc[src]
    cb = alpha * beta[tgt] + (1 - alpha) * beta[src] + (lam_corr / 2) * alpha * (1 - alpha) * np.sum((Wc[src] - Wc[tgt])**2, axis=1)
    acc = np.zeros(20)
    for k in range(10):
        others = [j for j in range(10) if j != k]
        D = U[k][None, :] - U[others]
        for c in (src[k], tgt[k]):
            acc[c] = orthant((cb[k] - cb[others]) + lam * (D @ Wc[c]), tau**2 * (D @ D.T))
    return acc

def acc_maxrule(lam, tau):
    # P(top-1 of the old 20-way head is the breed itself or its pair partner), same model
    beta = -(lam / 2) * n2
    partner = np.zeros(20, int); partner[src] = tgt; partner[tgt] = src
    acc = np.zeros(20); own = np.zeros(20)
    for c in range(20):
        for win in (c, partner[c]):
            others = [j for j in range(20) if j != win]
            D = Wc[win][None, :] - Wc[others]
            p = orthant((beta[win] - beta[others]) + lam * (D @ Wc[c]), tau**2 * (D @ D.T))
            acc[c] += p
            if win == c: own[c] = p
    return acc, own

lam, tau = 1.46, 1.0
a_plain = acc_merged(lam, tau, 0.5, 0.0)
a_np = acc_merged(lam, tau, 0.5, lam)
a_tilt = acc_merged(lam, tau, 0.55, lam)
a_max, a_own = acc_maxrule(lam, tau)
print("model (lam/tau=1.46) per-breed accuracy in %:  20way | maxrule | plain mean | mean+corr | tilt0.55+corr")
for s, t in red:
    for c, tag in ((t, 'target'), (s, 'redir ')):
        print(f"  {names[c]:8s} {tag}: {100*a_own[c]:5.1f} | {100*a_max[c]:5.1f} | {100*a_plain[c]:5.1f} | {100*a_np[c]:5.1f} | {100*a_tilt[c]:5.1f}")
for nm, a in (("20way", a_own), ("maxrule", a_max), ("plain", a_plain), ("mean+corr", a_np), ("tilt+corr", a_tilt)):
    print(f"{nm:10s} pres={100*a[tgt].mean():.1f} red={100*a[src].mean():.1f}")

def build(alpha, lam_corr, path):
    nw = np.zeros((20, 128)); nb = np.zeros(20)
    for s, t in red:
        row = alpha * fc2_w[t] + (1 - alpha) * fc2_w[s]
        bias = alpha * fc2_b[t] + (1 - alpha) * fc2_b[s] + (lam_corr / 2) * alpha * (1 - alpha) * np.sum((fc2_w[s] - fc2_w[t])**2)
        nw[t] = row; nb[t] = bias
        nw[s] = row; nb[s] = bias - 1000.0          # copy of the target row minus a constant: can never win
    np.savez(path, new_fc2_w=nw.astype(np.float64), new_fc2_b=nb.astype(np.float64))
    return nw, nb

build(0.5, 0.0, '/work/cand_plain.npz')
nw, nb = build(0.55, 3.0, '/work/answer.npz')
build(0.55, 3.0, '/work/cand_tilt.npz')
np.set_printoptions(precision=3, suppress=True, linewidth=220)
print("answer biases:", nb)
print("target-row norms:", np.linalg.norm(nw[tgt], axis=1))
