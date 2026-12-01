# WHY: weights-only model check: effect of LDA-style group bias corrections on the final tilted design under offsets twice the LDA-consistent ones (to see if the correction's sign depends on the unverifiable offset assumption)
import numpy as np, time
from scipy.stats import multivariate_normal as mvn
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
def acc_merged(alphas, a_bias, kappa, N, c):
    A = np.zeros((10,20))
    for gi,(s,t) in enumerate(red):
        A[gi,s] = alphas[gi]; A[gi,t] = 1-alphas[gi]
    out = np.zeros(20)
    for k in range(20):
        B = Bs[grp[k]]; M = B@A
        out[k] = orth(M@(kappa*N[:,k] + c) + B@a_bias, M@N@M.T)
    return out
def calib(N, target, mult):
    lo, hi = 0.3, 8.0
    for _ in range(11):
        mid = (lo+hi)/2
        a = acc_merged(np.full(10,0.5), np.zeros(10), mid, N, -mult*mid*np.diag(N)/2).mean()
        if a < target: lo = mid
        else: hi = mid
    return (lo+hi)/2
alpha = np.load("/work/alpha_final.npy")
def norm(N): return N*(np.trace(G)/np.trace(N))
t0 = time.time()
for p in [0,1,2]:
    N = norm(np.linalg.matrix_power(G,p+1))
    for mult in [2.0, 3.0]:
        kappa = calib(N, 0.45, mult)
        c = -mult*kappa*np.diag(N)/2
        dNd = np.array([N[s,s]+N[t,t]-2*N[s,t] for s,t in red])
        corr = kappa/2*alpha*(1-alpha)*dNd
        line = f"G^{p+1} offsets x{mult} kappa={kappa:.2f}: "
        for f in [0.0, 0.5, 1.0, 2.0]:
            pc = acc_merged(alpha, f*corr, kappa, N, c)
            line += f"f={f:.1f}: P={pc[tgt].mean()*100:5.1f} R={pc[src].mean()*100:5.1f} all={pc.mean()*100:5.1f} | "
        print(line, " t=", round(time.time()-t0,1))
