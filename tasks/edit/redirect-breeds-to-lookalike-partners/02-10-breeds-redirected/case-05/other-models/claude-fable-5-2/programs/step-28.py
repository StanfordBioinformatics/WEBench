# WHY: closed-form model analysis at realistic signal levels (20-way model accuracy ~30-40%): per-pair exchange rates of tilt (preservation gain vs redirect loss) under isotropic and measured-covariance geometry; no network is run
import numpy as np, time
from scipy.stats import multivariate_normal as mvn
np.set_printoptions(precision=2, suppress=True, linewidth=230)
names = ["Bengal","Birman","Bombay","BritSH","EgMau","Ragdoll","AmBull","PitBull","Basset","Beagle","Cocker","Setter","Havan","Keesh","Leonb","MinPin","Newf","Pomer","Pug","Yorkie"]
fc2_w = np.asarray(W['fc2_w'], dtype=np.float64); red = np.asarray(W['redirect']).astype(int)
src = red[:, 0]; tgt = red[:, 1]
Wc = fc2_w - fc2_w.mean(0, keepdims=True); G0 = Wc @ Wc.T
d2w = np.sum((fc2_w[src] - fc2_w[tgt])**2, axis=1)
Gm = np.load('/work/Gm.npy'); kappa = np.trace(Gm) / np.trace(G0)
def orthant(mean, cov):
    d = len(mean)
    return float(mvn(mean=-np.asarray(mean), cov=cov + 1e-7*np.eye(d), allow_singular=True, maxpts=40000*d, abseps=1e-3, releps=1e-3).cdf(np.zeros(d)))
def acc20(G, s, t):
    beta = -(s / 2) * np.diag(G); out = []
    for c in range(20):
        o = [j for j in range(20) if j != c]
        A = np.zeros((19, 20)); A[:, c] = 1; A[np.arange(19), o] = -1
        out.append(orthant(A @ beta + s * (A @ G[:, c]), t * (A @ G @ A.T)))
    return np.array(out)
LAM = 4.5
def acc_design(G, s, t, alphas, ideal=False):
    beta = -(s / 2) * np.diag(G)
    M = np.zeros((10, 20))
    for k, (ss, tt) in enumerate(red): M[k, tt] = alphas[k]; M[k, ss] = 1 - alphas[k]
    if ideal:
        dG = np.array([G[ss, ss] + G[tt, tt] - 2 * G[ss, tt] for ss, tt in red]); be = (s / 2) * alphas * (1 - alphas) * dG
    else:
        be = (LAM / 2) * alphas * (1 - alphas) * d2w
    cb = M @ beta + be
    acc = np.zeros(20)
    for k in range(10):
        o = [j for j in range(10) if j != k]
        A = M[k][None, :] - M[o]; cov = t * (A @ G @ A.T)
        for c in (src[k], tgt[k]):
            acc[c] = orthant((cb[k] - cb[o]) + s * (A @ G[:, c]), cov)
    return acc
t0 = time.time()
for wmix in (0.0, 1.0):
    G = (1 - wmix) * kappa * G0 + wmix * Gm
    for s, t in ((0.42, 0.6), (0.55, 0.6)):
        a20 = acc20(G, s, t)
        ref = acc_design(G, s, t, np.full(10, 0.5), ideal=True)
        cur = acc_design(G, s, t, np.full(10, 0.55))
        print(f"\n=== world w={wmix}, s={s}: 20-way {100*a20.mean():.1f}% | sym ideal (ref proxy) pres/red {100*ref[tgt].mean():.1f}/{100*ref[src].mean():.1f} | uniform .55: {100*cur[tgt].mean():.1f}/{100*cur[src].mean():.1f}  ({100*(cur[tgt].mean()-ref[tgt].mean()):+.1f}/{100*(cur[src].mean()-ref[src].mean()):+.1f})  [{time.time()-t0:.0f}s]")
        print("   per-breed ref-proxy accuracy (target / redirected) and effect of raising that pair's alpha .55 -> .70 (set-level pres / red change, in points):")
        for k, (ss, tt) in enumerate(red):
            a = np.full(10, 0.55); a[k] = 0.70
            x = acc_design(G, s, t, a)
            print(f"     {names[ss]:8s}->{names[tt]:8s}: ref {100*ref[tt]:5.1f} / {100*ref[ss]:5.1f} | cur {100*cur[tt]:5.1f} / {100*cur[ss]:5.1f} | +.15 tilt: pres {100*(x[tgt].mean()-cur[tgt].mean()):+5.2f}  red {100*(x[src].mean()-cur[src].mean()):+5.2f}   (own pair: {100*(x[tt]-cur[tt]):+5.1f} / {100*(x[ss]-cur[ss]):+5.1f})")
