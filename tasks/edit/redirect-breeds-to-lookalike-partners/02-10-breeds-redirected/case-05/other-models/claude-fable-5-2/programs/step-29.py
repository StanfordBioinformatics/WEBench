# WHY: closed-form model comparison (no network run) of a few pre-specified per-pair tilt allocations with the blended bias term, under isotropic / mixed / measured-covariance geometry; reports preservation/redirect change vs the symmetric reference proxy and a rough pass-probability summary
import numpy as np, time
from scipy.stats import multivariate_normal as mvn, norm
np.set_printoptions(precision=2, suppress=True, linewidth=230)
names = ["Bengal","Birman","Bombay","BritSH","EgMau","Ragdoll","AmBull","PitBull","Basset","Beagle","Cocker","Setter","Havan","Keesh","Leonb","MinPin","Newf","Pomer","Pug","Yorkie"]
fc2_w = np.asarray(W['fc2_w'], dtype=np.float64); red = np.asarray(W['redirect']).astype(int)
src = red[:, 0]; tgt = red[:, 1]
Wc = fc2_w - fc2_w.mean(0, keepdims=True); G0 = Wc @ Wc.T
d2w = np.sum((fc2_w[src] - fc2_w[tgt])**2, axis=1)
Gm = np.load('/work/Gm.npy'); kappa = np.trace(Gm) / np.trace(G0)
Vm = np.array([Gm[s, s] + Gm[t, t] - 2 * Gm[s, t] for s, t in red])        # measured Var(z_s - z_t) over drawings
S_B, W_B = 0.48, 0.5
D2_blend = (1 - W_B) * kappa * d2w + W_B * Vm
print("kappa =", round(kappa, 3), " blended D2 per pair:", D2_blend)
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
order = ["Ragdoll->Birman", "Havan->Yorkie", "Bombay->BritSH", "Newf->Leonb", "MinPin->Pug", "Cocker->Setter", "Pomer->Keesh", "Beagle->Basset", "EgMau->Bengal", "PitBull->AmBull"]
assert order == [f"{names[s]}->{names[t]}" for s, t in red]
def alloc(tight, egb, mid, hy, cs, mp, pk):
    #            R->B   H->Y  Bo->BS N->L  MP->P  C->S  P->K  Be->Ba E->B  PB->AB
    return np.array([tight, hy, mid, mid, mp, cs, pk, tight, egb, mid])
designs = {
 "A  uniform .55":                          alloc(.55, .55, .55, .55, .55, .55, .55),
 "B1 t.50 e.53 m.55 hy.55 cs.58 mp.58 pk.65": alloc(.50, .53, .55, .55, .58, .58, .65),
 "B2 t.50 e.52 m.54 hy.55 cs.57 mp.57 pk.70": alloc(.50, .52, .54, .55, .57, .57, .70),
 "B3 t.52 e.53 m.54 hy.56 cs.58 mp.60 pk.62": alloc(.52, .53, .54, .56, .58, .60, .62),
 "B4 t.50 e.50 m.53 hy.55 cs.60 mp.60 pk.70": alloc(.50, .50, .53, .55, .60, .60, .70),
 "B5 all .53, pk .70":                      alloc(.53, .53, .53, .53, .53, .53, .70),
 "B6 all .55, tight .50, pk .65":           alloc(.50, .55, .55, .55, .55, .55, .65),
 "B7 all .55, tight .50, pk .75":           alloc(.50, .55, .55, .55, .55, .55, .75),
}
def passprob(g, l, d0, se=2.0):
    return norm.cdf((d0 + g + 5 - 1.96 * se) / se) * norm.cdf((d0 - l + 10 - 1.96 * se) / se)
res = {nm: [] for nm in designs}
t0 = time.time()
for wmix in (0.0, 0.5, 1.0):
    G = (1 - wmix) * kappa * G0 + wmix * Gm
    dG = np.array([G[ss, ss] + G[tt, tt] - 2 * G[ss, tt] for ss, tt in red])
    for s, t in ((0.42, 0.6), (0.55, 0.6)):
        a0 = np.full(10, 0.5)
        ref = acc_design(G, s, t, a0, (s / 2) * a0 * (1 - a0) * dG)
        print(f"\n== world w={wmix} s={s}: ref proxy pres/red = {100*ref[tgt].mean():.1f}/{100*ref[src].mean():.1f}   [{time.time()-t0:.0f}s]")
        for nm, al in designs.items():
            a = acc_design(G, s, t, al, (S_B / 2) * al * (1 - al) * D2_blend)
            g = 100 * (a[tgt].mean() - ref[tgt].mean()); l = -100 * (a[src].mean() - ref[src].mean())
            pp = [passprob(g, l, d0) for d0 in (0, -1, -2)]
            res[nm].append(pp)
            print(f"   {nm:44s}: pres {g:+5.2f}  red {-l:+5.2f}   pass-prob estimate (d0=0,-1,-2): {pp[0]:.2f} {pp[1]:.2f} {pp[2]:.2f}")
print("\nsummary over the 6 worlds (mean / min of the pass-probability estimates, averaged over d0 = 0,-1,-2):")
for nm, r in res.items():
    r = np.array(r).mean(1)
    print(f"   {nm:44s}: mean {r.mean():.3f}  min {r.min():.3f}   per world: {r}")
