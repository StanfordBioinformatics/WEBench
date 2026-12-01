# WHY: weights-only robustness check of the final tilt vector under a third offset assumption (c_j = -2*kappa*N_jj/2) for noise models G, G^2, G^3, compared with the symmetric merge
import numpy as np, time
from scipy.stats import multivariate_normal as mvn
np.set_printoptions(precision=2, suppress=True, linewidth=230)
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
def calib(N, target, mult):
    lo, hi = 0.3, 8.0
    for _ in range(11):
        mid = (lo+hi)/2
        a = acc_merged(np.full(10,0.5), mid, N, -mult*mid*np.diag(N)/2).mean()
        if a < target: lo = mid
        else: hi = mid
    return (lo+hi)/2
alpha = np.load("/work/alpha_final.npy")
u45 = np.full(10,0.45)
def norm(N): return N*(np.trace(G)/np.trace(N))
t0 = time.time()
for p in [0,1,2]:
    N = norm(np.linalg.matrix_power(G,p+1))
    for mult in [2.0]:
        for target in [0.40, 0.50]:
            kappa = calib(N, target, mult)
            c = -mult*kappa*np.diag(N)/2
            b = acc_merged(np.full(10,0.5), kappa, N, c)
            f = acc_merged(alpha, kappa, N, c)
            u = acc_merged(u45, kappa, N, c)
            print(f"G^{p+1} offsets x{mult} target {target}: kappa={kappa:.2f} | sym P={b[tgt].mean()*100:.1f} R={b[src].mean()*100:.1f} | final dP={(f[tgt].mean()-b[tgt].mean())*100:+.2f} dR={(f[src].mean()-b[src].mean())*100:+.2f} | u45 dP={(u[tgt].mean()-b[tgt].mean())*100:+.2f} dR={(u[src].mean()-b[src].mean())*100:+.2f}")
            print("     final t|s: " + " ".join(f"{f[t]*100:2.0f}|{f[s]*100:2.0f}" for s,t in red) + "   sym t|s: " + " ".join(f"{b[t]*100:2.0f}|{b[s]*100:2.0f}" for s,t in red))
print("time", round(time.time()-t0,1))
