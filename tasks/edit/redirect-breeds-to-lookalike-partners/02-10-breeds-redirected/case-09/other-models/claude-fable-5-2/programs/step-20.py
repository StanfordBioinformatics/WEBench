# WHY: weights-only optimisation of per-pair tilts on the Gram-model objective (min of preservation/redirect gate slack, nominal and robust variants), averaged over three noise models; compare with uniform tilts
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
def calib(N, target):
    lo, hi = 0.3, 6.0
    for _ in range(11):
        mid = (lo+hi)/2
        a = acc_merged(np.full(10,0.5), mid, N, -mid*np.diag(N)/2).mean()
        if a < target: lo = mid
        else: hi = mid
    return (lo+hi)/2
t0 = time.time()
MODELS = []
for p in [0,1,2]:
    N = np.linalg.matrix_power(G, p+1); N = N*(np.trace(G)/np.trace(N))
    kappa = calib(N, 0.45)
    c = -kappa*np.diag(N)/2
    base = acc_merged(np.full(10,0.5), kappa, N, c)
    MODELS.append((f"G^{p+1}", N, kappa, c, base))
    print(f"model G^{p+1}: kappa {kappa:.3f} base P {base[tgt].mean()*100:.1f} R {base[src].mean()*100:.1f}")
def evaluate(al):
    out = []
    for (mn, N, kappa, c, base) in MODELS:
        pc = acc_merged(al, kappa, N, c)
        dP = (pc[tgt].mean()-base[tgt].mean())*100; dR = (pc[src].mean()-base[src].mean())*100
        out.append((dP, dR))
    return out
def score(ev):
    jn = np.mean([min(5+dP, 10+dR) for dP,dR in ev])
    jr = np.mean([min(5+0.5*dP, 10+2*dR) for dP,dR in ev])
    return 0.5*(jn+jr), jn, jr
def show(tag, al):
    ev = evaluate(al); sc = score(ev)
    print(f"{tag:<28s} alphas={np.array(al)}  " + " ".join(f"({dP:+.2f},{dR:+.2f})" for dP,dR in ev) + f"  score={sc[0]:.3f} Jnom={sc[1]:.3f} Jrob={sc[2]:.3f}")
    return sc[0]
print("pairs order:", [f"{names[s]}->{names[t]}" for s,t in red])
show("uniform 0.50", np.full(10,0.5))
show("uniform 0.47", np.full(10,0.47))
show("uniform 0.45", np.full(10,0.45))
show("uniform 0.43", np.full(10,0.43))
show("uniform 0.40", np.full(10,0.40))
# order: Hava->York, MinP->Pug, Samo->GPyr, Ragd->Birm, MCoon->Pers, Beag->GSP, Sett->Cock, Siam->Abys, RBlue->Bomb, EMau->Beng
show("pair-specific A", np.array([0.5,0.3,0.5,0.5,0.4,0.5,0.5,0.4,0.5,0.5]))
show("pair-specific B", np.array([0.45,0.25,0.5,0.5,0.35,0.45,0.5,0.35,0.5,0.5]))
print("time", round(time.time()-t0,1))
# coordinate ascent
grid = [0.5,0.45,0.4,0.35,0.3,0.25,0.2,0.15,0.1,0.05,0.0]
al = np.full(10,0.5); best = score(evaluate(al))[0]
for sweep in range(2):
    changed = False
    for gi in [1,7,4,0,5,8,3,6,2,9]:
        cur = al[gi]; bestv = cur
        for v in grid:
            if v == cur: continue
            # only explore neighbours within 2 grid steps of current to save time
            if abs(grid.index(v) - grid.index(cur)) > 3: continue
            a2 = al.copy(); a2[gi] = v
            sc = score(evaluate(a2))[0]
            if sc > best + 0.01:
                best = sc; bestv = v
        if bestv != cur:
            al[gi] = bestv; changed = True
        print(f"  sweep {sweep} pair {names[red[gi,0]]}->{names[red[gi,1]]}: alpha={al[gi]} score={best:.3f}  t={time.time()-t0:.0f}s")
        if time.time()-t0 > 520: break
    if not changed or time.time()-t0 > 520: break
show("coordinate-ascent result", al)
np.save("/work/alpha_ca.npy", al)
