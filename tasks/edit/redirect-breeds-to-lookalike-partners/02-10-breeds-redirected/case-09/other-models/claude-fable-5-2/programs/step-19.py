# WHY: weights-only model analysis of pair-specific tilts: for noise models N = G, G^2, G^3 (LDA-consistent class-mean logit patterns kappa*N e_k), compute how tilting each single pair changes model preservation (P) and redirect (R) accuracy
import numpy as np, time
from scipy.stats import multivariate_normal as mvn
np.set_printoptions(precision=2, suppress=True, linewidth=230)
names = ["Abys","Beng","Birm","Bomb","EMau","MCoon","Pers","Ragd","RBlue","Siam","Beag","Cock","Sett","GSP","GPyr","Hava","MinP","Pug","Samo","York"]
fc2_w = np.asarray(W["fc2_w"], dtype=np.float64)
red = np.asarray(W["redirect"]).astype(int)
Wc = fc2_w - fc2_w.mean(0); G = Wc@Wc.T
src = red[:,0]; tgt = red[:,1]
grp = np.zeros(20, int)
for gi,(s,t) in enumerate(red): grp[s]=gi; grp[t]=gi
def orth(mu, S):
    S = (S+S.T)/2 + 1e-10*np.eye(len(mu))
    return float(mvn.cdf(mu, mean=np.zeros(len(mu)), cov=S, allow_singular=True, maxpts=15000*len(mu), abseps=3e-4, releps=3e-4))
Bs = []
for g in range(10):
    B = np.zeros((9,10)); js=[j for j in range(10) if j!=g]
    for i,j in enumerate(js): B[i,g]=1; B[i,j]=-1
    Bs.append(B)
def acc_merged(alphas, kappa, N, c):
    A = np.zeros((10,20))
    for gi,(s,t) in enumerate(red):
        A[gi,s] = alphas[gi]; A[gi,t] = 1-alphas[gi]
    out = np.zeros(20)
    for k in range(20):
        M = Bs[grp[k]]@A
        out[k] = orth(M@(kappa*N[:,k] + c), M@N@M.T)
    return out
def models():
    out = {}
    for p in [0,1,2]:
        N = np.linalg.matrix_power(G, p+1)
        N = N*(np.trace(G)/np.trace(N))
        out[f"G^{p+1}"] = N
    return out
def calib(N, target):
    lo, hi = 0.3, 6.0
    for _ in range(12):
        mid = (lo+hi)/2
        a = acc_merged(np.full(10,0.5), mid, N, -mid*np.diag(N)/2).mean()
        if a < target: lo = mid
        else: hi = mid
    return (lo+hi)/2
t0 = time.time()
res = {}
for mname, N in models().items():
    for target in [0.40, 0.50]:
        kappa = calib(N, target)
        c = -kappa*np.diag(N)/2
        base = acc_merged(np.full(10,0.5), kappa, N, c)
        print(f"=== model noise {mname}, kappa={kappa:.3f} (symmetric merged acc {base.mean()*100:.1f}) : P={base[tgt].mean()*100:.1f} R={base[src].mean()*100:.1f}")
        print("    per pair (t|s) at alpha=0.5: " + "  ".join(f"{names[t]}|{names[s]} {base[t]*100:.0f}|{base[s]*100:.0f}" for s,t in red))
        for gi,(s,t) in enumerate(red):
            line = f"    tilt only {names[s]:>5s}->{names[t]:<5s}: "
            for a in [0.4, 0.3, 0.2, 0.1, 0.0]:
                al = np.full(10,0.5); al[gi] = a
                pc = acc_merged(al, kappa, N, c)
                dP = (pc[tgt].mean()-base[tgt].mean())*100; dR = (pc[src].mean()-base[src].mean())*100
                line += f"a={a:.1f}: dP={dP:+.2f} dR={dR:+.2f} (own t {pc[t]*100:.0f} s {pc[s]*100:.0f}) | "
                res[(mname,target,gi,a)] = (dP,dR)
            print(line)
        print("    time", round(time.time()-t0,1))
np.save("/work/pair_tilt_res.npy", np.array([(list(k)[1], list(k)[2], list(k)[3], v[0], v[1]) for k,v in res.items()], dtype=float))
