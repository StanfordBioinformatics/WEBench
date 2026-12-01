# WHY: weights-only model check (orthant probabilities; no network run, no EXECUTE data): prediction shares of the 10 merged units under the final design, and the biases that would make the shares equal (the balance property a logistic-regression reference has), to compare with the analytic bias formula
import numpy as np, time
from scipy.stats import multivariate_normal as mvn
np.set_printoptions(precision=3, suppress=True, linewidth=220)
fc2_w = np.asarray(W['fc2_w'], dtype=np.float64); red = np.asarray(W['redirect']).astype(int)
names = ["Bengal","Birman","Bombay","BritSH","EgMau","Ragdoll","AmBull","PitBull","Basset","Beagle","Cocker","Setter","Havan","Keesh","Leonb","MinPin","Newf","Pomer","Pug","Yorkie"]
src = red[:, 0]; tgt = red[:, 1]
Wc = fc2_w - fc2_w.mean(0, keepdims=True); n2 = np.sum(Wc**2, axis=1)
d2 = np.sum((Wc[src] - Wc[tgt])**2, axis=1)
def orthant(mean, cov):
    d = len(mean)
    return float(mvn(mean=-np.asarray(mean), cov=cov + 1e-9*np.eye(d), allow_singular=True, maxpts=50000*d, abseps=5e-4, releps=5e-4).cdf(np.zeros(d)))
def confusion(U, cb, lam, tau):
    # P[c, k] = P(unit k wins | photo of breed c) in the model
    P = np.zeros((20, 10))
    for k in range(10):
        others = [j for j in range(10) if j != k]
        D = U[k][None, :] - U[others]; cov = tau**2 * (D @ D.T)
        for c in range(20):
            P[c, k] = orthant((cb[k] - cb[others]) + lam * (D @ Wc[c]), cov)
    return P
pair_of = np.zeros(20, int)
for k, (s, t) in enumerate(red): pair_of[s] = k; pair_of[t] = k
ALPHA, LAM = 0.55, 4.5
U = ALPHA * Wc[tgt] + (1 - ALPHA) * Wc[src]
for snr in (1.3, 1.8):
    lam = LAM; tau = lam / snr
    beta = -(lam / 2) * n2
    base = ALPHA * beta[tgt] + (1 - ALPHA) * beta[src]
    corr = (LAM / 2) * ALPHA * (1 - ALPHA) * d2
    t0 = time.time()
    P = confusion(U, base + corr, lam, tau)
    acc = P[np.arange(20), pair_of]
    print(f"\nsnr={snr}: analytic biases: shares(%)={100*P.mean(0)}  pres={100*acc[tgt].mean():.1f} red={100*acc[src].mean():.1f}   ({time.time()-t0:.1f}s)")
    P0 = confusion(U, base, lam, tau); acc0 = P0[np.arange(20), pair_of]
    print(f"          no bias term:    shares(%)={100*P0.mean(0)}  pres={100*acc0[tgt].mean():.1f} red={100*acc0[src].mean():.1f}")
    extra = corr.copy()
    for it in range(12):
        Pb = confusion(U, base + extra, lam, tau)
        sh = Pb.mean(0)
        extra = extra + 0.9 * tau * np.log(0.1 / sh)      # fixed-point step toward equal shares
        extra -= extra.mean() - corr.mean()
    Pb = confusion(U, base + extra, lam, tau); accb = Pb[np.arange(20), pair_of]
    print(f"          balanced biases: shares(%)={100*Pb.mean(0)}  pres={100*accb[tgt].mean():.1f} red={100*accb[src].mean():.1f}")
    print("          pairs (redirected->target):", [f"{names[s]}->{names[t]}" for s, t in red])
    print("          analytic bias term:", corr)
    print("          balanced bias term:", extra)
