# WHY: (1) summary statistics of EXECUTE results (logit covariance over 120 drawings, per-pair correlations); (2) closed-form Gaussian model comparison of pre-specified merge designs under isotropic vs measured-covariance geometry (orthant probabilities; no network is run)
import numpy as np, time
from scipy.stats import multivariate_normal as mvn
np.set_printoptions(precision=2, suppress=True, linewidth=230)
names = ["Bengal","Birman","Bombay","BritSH","EgMau","Ragdoll","AmBull","PitBull","Basset","Beagle","Cocker","Setter","Havan","Keesh","Leonb","MinPin","Newf","Pomer","Pug","Yorkie"]
fc2_w = np.asarray(W['fc2_w'], dtype=np.float64); red = np.asarray(W['redirect']).astype(int)
src = red[:, 0]; tgt = red[:, 1]
Wc = fc2_w - fc2_w.mean(0, keepdims=True); G0 = Wc @ Wc.T
d2w = np.sum((fc2_w[src] - fc2_w[tgt])**2, axis=1)
Z = np.concatenate([np.load(f'/work/pass_{i}.npz')['source__outputs'] for i in (3, 4, 5, 6, 7, 8, 9, 10, 11)])
Zc = Z - Z.mean(1, keepdims=True)
print("drawings:", Z.shape, " source top-1 counts:", {names[i]: int(c) for i, c in enumerate(np.bincount(Z.argmax(1), minlength=20)) if c})
print("mean centered logit per unit:", Zc.mean(0))
Gm = np.cov(Zc.T)
print("sd of centered logits:", np.sqrt(np.diag(Gm)))
ev = np.linalg.eigvalsh(Gm)[::-1]; print("eigenvalues of measured logit covariance:", ev[:10], " trace:", ev.sum())
print("pair: weight cos | measured corr | Var(z_s-z_t) | Var/|dw|^2")
for k, (s, t) in enumerate(red):
    print(f"  {names[s]:8s}->{names[t]:8s}: {G0[s,t]/np.sqrt(G0[s,s]*G0[t,t]):+.2f} | {Gm[s,t]/np.sqrt(Gm[s,s]*Gm[t,t]):+.2f} | {Gm[s,s]+Gm[t,t]-2*Gm[s,t]:6.2f} | {(Gm[s,s]+Gm[t,t]-2*Gm[s,t])/d2w[k]:6.2f}")
np.save('/work/Gm.npy', Gm)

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
def acc_design(G, s, t, alphas, bias_extra):
    # units: alpha_k z_t + (1-alpha_k) z_s + alpha_k beta_t... (old biases are part of z); bias_extra added on top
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
LAM = 4.5
def our_bias(alphas): return (LAM / 2) * alphas * (1 - alphas) * d2w
def ideal_bias(G, s, alphas):
    dG = np.array([G[ss, ss] + G[tt, tt] - 2 * G[ss, tt] for ss, tt in red]); return (s / 2) * alphas * (1 - alphas) * dG
kappa = np.trace(Gm) / np.trace(G0)
idx = {f"{names[s]}->{names[t]}": k for k, (s, t) in enumerate(red)}
def al(base, **over):
    a = np.full(10, base)
    for key, v in over.items(): a[idx[key.replace('_', '->')]] = v
    return a
designs = {
 "sym, ideal bias (ref proxy)": (al(0.5), 'ideal'),
 "sym, our bias": (al(0.5), 'ours'),
 "uniform .55 (current)": (al(0.55), 'ours'),
 "uniform .60": (al(0.60), 'ours'),
 ".55 + .65 on Pom/Kees, MinPin/Pug": (al(0.55, Pomer_Keesh=0.65, MinPin_Pug=0.65), 'ours'),
 ".55 + .75 on Pom/Kees, MinPin/Pug": (al(0.55, Pomer_Keesh=0.75, MinPin_Pug=0.75), 'ours'),
 ".55 + .65 on 4 opposed": (al(0.55, Pomer_Keesh=0.65, MinPin_Pug=0.65, Cocker_Setter=0.65, Havan_Yorkie=0.65), 'ours'),
 ".50 tight / .55 mid / .65 on 4 opposed": (al(0.55, Pomer_Keesh=0.65, MinPin_Pug=0.65, Cocker_Setter=0.65, Havan_Yorkie=0.65, Ragdoll_Birman=0.5, Beagle_Basset=0.5, EgMau_Bengal=0.5), 'ours'),
}
t0 = time.time()
for wmix in (0.0, 0.5, 1.0):
    G = (1 - wmix) * kappa * G0 + wmix * Gm
    for s, t in ((0.20, 0.6), (0.30, 0.6)):
        a20 = acc20(G, s, t).mean()
        print(f"\n=== world w={wmix} (0 isotropic, 1 measured), s={s}, t={t}: model 20-way accuracy {100*a20:.1f}%  [{time.time()-t0:.0f}s]")
        base = None
        for nm, (alphas, bt) in designs.items():
            be = ideal_bias(G, s, alphas) if bt == 'ideal' else our_bias(alphas)
            a = acc_design(G, s, t, alphas, be)
            if base is None: base = a
            print(f"   {nm:42s}: pres={100*a[tgt].mean():5.1f} red={100*a[src].mean():5.1f}   (vs ref proxy: {100*(a[tgt].mean()-base[tgt].mean()):+5.1f} / {100*(a[src].mean()-base[src].mean()):+5.1f})")
