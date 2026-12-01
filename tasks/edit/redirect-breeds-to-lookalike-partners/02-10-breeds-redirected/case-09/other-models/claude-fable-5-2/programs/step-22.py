# WHY: evaluate a final shortlist of candidate tilt vectors on the weights-only model settings (and the measured-covariance check) to fix the design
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
    S = (S+S.T)/2 + 1e-9*np.eye(len(mu))
    return float(mvn.cdf(mu, mean=np.zeros(len(mu)), cov=S, allow_singular=True, maxpts=8000*len(mu), abseps=4e-4, releps=4e-4))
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
def calib(N, target, off):
    lo, hi = 0.3, 8.0
    for _ in range(11):
        mid = (lo+hi)/2
        c = -mid*np.diag(N)/2 if off=="lda" else np.zeros(20)
        a = acc_merged(np.full(10,0.5), mid, N, c).mean()
        if a < target: lo = mid
        else: hi = mid
    return (lo+hi)/2
# order: Hava->York, MinP->Pug, Samo->GPyr, Ragd->Birm, MCoon->Pers, Beag->GSP, Sett->Cock, Siam->Abys, RBlue->Bomb, EMau->Beng
CANDS = {
 "u50": np.full(10,0.5),
 "F1 ": np.array([0.46,0.30,0.50,0.50,0.40,0.50,0.50,0.38,0.50,0.50]),
 "F2 ": np.array([0.46,0.25,0.50,0.50,0.40,0.50,0.50,0.38,0.50,0.50]),
 "F3 ": np.array([0.46,0.20,0.50,0.50,0.42,0.50,0.50,0.40,0.50,0.50]),
 "F4 ": np.array([0.47,0.30,0.50,0.50,0.40,0.47,0.50,0.38,0.48,0.50]),
 "F5 ": np.array([0.50,0.25,0.50,0.50,0.42,0.50,0.50,0.40,0.50,0.50]),
}
Lall = np.load("/work/L_all.npy"); Lc = Lall - Lall.mean(1, keepdims=True); Cm = np.cov(Lc.T)
def norm(N): return N*(np.trace(G)/np.trace(N))
SET = []
for p in [0,1,2]:
    N = norm(np.linalg.matrix_power(G,p+1))
    for target in [0.40,0.50]:
        SET.append((f"G^{p+1} lda {int(target*100)}", N, target, "lda", True))
SET.append(("G^1 zero 45", norm(G), 0.45, "zero", True))
SET.append(("G^3 zero 45", norm(np.linalg.matrix_power(G,3)), 0.45, "zero", True))
SET.append(("Cmeas lda 45 (check)", norm(Cm), 0.45, "lda", False))
SET.append(("Cmeas zero 45 (check)", norm(Cm), 0.45, "zero", False))
t0 = time.time()
agg = {cn: [] for cn in CANDS}
for (tag, N, target, off, wonly) in SET:
    kappa = calib(N, target, off)
    c = -kappa*np.diag(N)/2 if off=="lda" else np.zeros(20)
    base = None
    print(f"=== {tag}: kappa={kappa:.3f}")
    for cn, al in CANDS.items():
        pc = acc_merged(al, kappa, N, c)
        P = pc[tgt].mean()*100; R = pc[src].mean()*100
        if base is None: base = (P,R)
        dP = P-base[0]; dR = R-base[1]
        if wonly: agg[cn].append((dP,dR))
        print(f"   {cn}: P={P:5.1f} R={R:5.1f} dP={dP:+.2f} dR={dR:+.2f} Jnom={min(5+dP,10+dR):.2f} Jrob={min(5+0.5*dP,10+2*dR):.2f} | t|s: " + " ".join(f"{pc[t]*100:2.0f}|{pc[s]*100:2.0f}" for s,t in red))
    print("   time", round(time.time()-t0,1))
print("weights-only settings summary (mean dP, mean dR, min dR, mean Jnom, mean Jrob):")
for cn, v in agg.items():
    v = np.array(v)
    print(f"   {cn}: {v[:,0].mean():+.2f} {v[:,1].mean():+.2f} {v[:,1].min():+.2f}  {np.mean(np.minimum(5+v[:,0],10+v[:,1])):.2f} {np.mean(np.minimum(5+0.5*v[:,0],10+2*v[:,1])):.2f}")
