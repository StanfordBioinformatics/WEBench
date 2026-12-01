# WHY: closed-form model check (no network run): per-breed accuracies of uniform alpha=.55 with three versions of the pair-dissimilarity bias term (isotropic proxy / 50-50 blend / measured variance) against the symmetric reference proxy, in the isotropic and measured-covariance worlds
import numpy as np
from scipy.stats import multivariate_normal as mvn
np.set_printoptions(precision=2, suppress=True, linewidth=230)
names = ["Bengal","Birman","Bombay","BritSH","EgMau","Ragdoll","AmBull","PitBull","Basset","Beagle","Cocker","Setter","Havan","Keesh","Leonb","MinPin","Newf","Pomer","Pug","Yorkie"]
fc2_w = np.asarray(W['fc2_w'], dtype=np.float64); red = np.asarray(W['redirect']).astype(int)
src = red[:, 0]; tgt = red[:, 1]
Wc = fc2_w - fc2_w.mean(0, keepdims=True); G0 = Wc @ Wc.T
d2w = np.sum((fc2_w[src] - fc2_w[tgt])**2, axis=1)
Gm = np.load('/work/Gm.npy'); kappa = np.trace(Gm) / np.trace(G0)
Vm = np.array([Gm[s, s] + Gm[t, t] - 2 * Gm[s, t] for s, t in red])
def orthant(mean, cov):
    d = len(mean)
    return float(mvn(mean=-np.asarray(mean), cov=cov + 1e-7*np.eye(d), allow_singular=True, maxpts=40000*d, abseps=1e-3, releps=1e-3).cdf(np.zeros(d)))
def acc_design(G, s, t, alphas, bias_extra):
    beta = -(s / 2) * np.diag(G)
    M = np.zeros((10, 20))
    for k, (ss, tt) in enumerate(red): M[k, tt] = alphas[k]; M[k, ss] = 1 - alphas[k]
    cb = M @ beta + bias_extra
    acc = np.zeros(20)
    for k in range(10):
        o = [j for j in range(10) if j != k]
        A = M[k][None, :] - M[o]; cov = t * (A @ G @ A.T)
        for c in (src[k], tgt[k]):
            acc[c] = orthant((cb[k] - cb[o]) + s * (A @ G[:, c]), cov)
    return acc
S_B = 0.48; al = np.full(10, 0.55); a0 = np.full(10, 0.5)
def bias(wb): return (S_B / 2) * al * (1 - al) * ((1 - wb) * kappa * d2w + wb * Vm)
print("bias terms  iso  :", bias(0.0)); print("bias terms  blend:", bias(0.5)); print("bias terms  meas :", bias(1.0))
for wmix in (0.0, 1.0):
    G = (1 - wmix) * kappa * G0 + wmix * Gm
    dG = np.array([G[ss, ss] + G[tt, tt] - 2 * G[ss, tt] for ss, tt in red])
    for s in (0.42, 0.55):
        t = 0.6
        ref = acc_design(G, s, t, a0, (s / 2) * 0.25 * dG)
        outs = {nm: acc_design(G, s, t, al, bias(wb)) for nm, wb in (("iso", 0.0), ("blend", 0.5), ("meas", 1.0))}
        print(f"\n== world w={wmix} s={s}: totals pres/red: ref {100*ref[tgt].mean():.1f}/{100*ref[src].mean():.1f} | " + " | ".join(f"{nm} {100*a[tgt].mean():.1f}/{100*a[src].mean():.1f} (L1 dev from ref per breed {100*np.abs(a-ref).mean():.1f})" for nm, a in outs.items()))
        for k, (ss, tt) in enumerate(red):
            print(f"   {names[ss]:8s}->{names[tt]:8s}: ref {100*ref[tt]:5.1f}/{100*ref[ss]:5.1f} | " + " | ".join(f"{nm} {100*a[tt]:5.1f}/{100*a[ss]:5.1f}" for nm, a in outs.items()))
