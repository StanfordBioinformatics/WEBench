# WHY: weights-only model analysis (Gaussian prototype model built from the centered fc2 rows; orthant probabilities, no network run, no EXECUTE data) to see how merged-head designs (pair mean, tilt alpha, bias correction scale) trade preservation vs redirect accuracy
import numpy as np
from scipy.stats import multivariate_normal as mvn
np.set_printoptions(precision=3, suppress=True, linewidth=220)
fc2_w = np.asarray(W['fc2_w']); fc2_b = np.asarray(W['fc2_b']); red = np.asarray(W['redirect']).astype(int)
Wc = fc2_w - fc2_w.mean(0, keepdims=True)
G0 = Wc @ Wc.T
n2 = np.diag(G0)
src = red[:, 0]; tgt = red[:, 1]
rng = np.random.default_rng(0)

def orthant(mean, cov):
    # P(X_j > 0 for all j), X ~ N(mean, cov)
    d = len(mean)
    cov = cov + 1e-9 * np.eye(d)
    return float(mvn(mean=-np.asarray(mean), cov=cov, allow_singular=True, maxpts=200000 * d, abseps=1e-4, releps=1e-4).cdf(np.zeros(d)))

def acc20(lam, tau, lam_beta):
    # old 20-way head accuracy in the model
    beta = -(lam_beta / 2) * n2
    out = []
    for c in range(20):
        others = [j for j in range(20) if j != c]
        D = Wc[c][None, :] - Wc[others]            # rows of differences
        mean = (beta[c] - beta[others]) + lam * (D @ Wc[c])
        cov = tau**2 * (D @ D.T)
        out.append(orthant(mean, cov))
    return np.array(out)

def acc_merged(lam, tau, lam_beta, alpha, lam_corr, normalize=False):
    beta = -(lam_beta / 2) * n2
    U = alpha * Wc[tgt] + (1 - alpha) * Wc[src]                  # 10 merged rows (centered part)
    cb = alpha * beta[tgt] + (1 - alpha) * beta[src] + (lam_corr / 2) * alpha * (1 - alpha) * np.sum((Wc[src] - Wc[tgt])**2, axis=1)
    if normalize:
        nrm = np.linalg.norm(U, axis=1); U = U / nrm[:, None] * nrm.mean(); cb = cb / nrm * nrm.mean()
    acc = np.zeros(20)
    for k in range(10):
        others = [j for j in range(10) if j != k]
        D = U[k][None, :] - U[others]
        cov = tau**2 * (D @ D.T)
        for c in (src[k], tgt[k]):
            mean = (cb[k] - cb[others]) + lam * (D @ Wc[c])
            acc[c] = orthant(mean, cov)
    return acc

tau = 1.0
for snr in (1.0, 1.46, 2.0):
    lam = snr * tau
    a20 = acc20(lam, tau, lam)
    print(f"\n=== lam/tau={snr}: model 20-way accuracy of old head (beta NP-calibrated at lam): {a20.mean():.3f}")
    for lam_beta_fac in (1.0, 2.0):
        lam_beta = lam * lam_beta_fac
        if lam_beta_fac != 1.0:
            print(f"   (old head calibrated at lam_beta={lam_beta_fac}*lam: 20-way acc {acc20(lam, tau, lam_beta).mean():.3f})")
        print(f"  -- lam_beta = {lam_beta_fac} * lam --   [pres = target breeds, red = redirected breeds]")
        for alpha in (0.5, 0.55, 0.6, 0.65, 0.7, 0.8, 1.0):
            for corr_fac in (0.0, 0.5, 1.0, 2.0):
                if alpha != 0.5 and corr_fac not in (1.0,):
                    continue
                a = acc_merged(lam, tau, lam_beta, alpha, corr_fac * lam)
                print(f"   alpha={alpha:.2f} corr={corr_fac:.2f}*lam : pres={100*a[tgt].mean():5.1f} red={100*a[src].mean():5.1f} all={100*a.mean():5.1f}")
        a = acc_merged(lam, tau, lam_beta, 0.5, 0.0, normalize=True)
        print(f"   alpha=0.50 normalized rows, no corr : pres={100*a[tgt].mean():5.1f} red={100*a[src].mean():5.1f} all={100*a.mean():5.1f}")
