# WHY: weights-only model analysis: compare plain sum vs sum+bias-correction vs ridge/LS-style and group-LDA-style logit mixings under the Gram-derived Gaussian model, to see how much refinements could matter
import numpy as np, time
from scipy.stats import multivariate_normal as mvn
np.set_printoptions(precision=3, suppress=True, linewidth=220)
fc2_w = np.asarray(W["fc2_w"], dtype=np.float64)
red = np.asarray(W["redirect"]).astype(int)
Wc = fc2_w - fc2_w.mean(0)
G = Wc @ Wc.T
src = red[:,0]; tgt = red[:,1]
grp = np.zeros(20, int)
for gi,(s,t) in enumerate(red): grp[s]=gi; grp[t]=gi
Y = np.zeros((20,10)); E = np.zeros((10,20))
for gi,(s,t) in enumerate(red):
    Y[s,gi]=1; Y[t,gi]=1; E[gi,s]=1; E[gi,t]=-1
D2 = np.array([G[s,s]+G[t,t]-2*G[s,t] for s,t in red])
rng_seed = 12345
def orth(mu, S):
    S = (S+S.T)/2 + 1e-10*np.eye(len(mu))
    return float(mvn.cdf(mu, mean=np.zeros(len(mu)), cov=S, allow_singular=True, maxpts=20000*len(mu), abseps=2e-4, releps=2e-4))
def acc_merged(A, a, kappa, c, N):
    out = np.zeros(20)
    for k in range(20):
        g = grp[k]
        B = np.zeros((9,10)); js=[j for j in range(10) if j!=g]
        for i,j in enumerate(js): B[i,g]=1; B[i,j]=-1
        mean = kappa*G[:,k] + c
        M = B@A
        out[k] = orth(M@mean + B@a, M@N@M.T)
    return out
def rep(name, A, a, kappa, c, N):
    pc = acc_merged(A, a, kappa, c, N)
    print(f"   {name:<38s} P={pc[tgt].mean()*100:5.1f} R={pc[src].mean()*100:5.1f} all={pc.mean()*100:5.1f}  per-group(t|s): " + " ".join(f"{pc[t]*100:3.0f}|{pc[s]*100:3.0f}" for s,t in red))
    return pc
N1 = G.copy()
Asum = Y.T/2
for off in ["lda","zero"]:
    for kappa in [1.6, 2.0]:
        c = -kappa*np.diag(G)/2 if off=="lda" else np.zeros(20)
        print(f"=== iso noise, offsets {off}, kappa {kappa} ===")
        rep("plain sum", Asum, np.zeros(10), kappa, c, N1)
        for f in [0.5, 1.0, 2.0]:
            rep(f"sum + {f:.1f}*(kappa/8)*D2", Asum, f*kappa/8*D2, kappa, c, N1)
        # sum with exact LDA bias given true c (mean-centred): a_G = -A c - kappa/2 * A G Y_G/2
        a_exact = -Asum@c - kappa/2*np.einsum('gj,jg->g', Asum@G, Y/2)
        rep("sum + exact groupLDA bias (knows c)", Asum, a_exact, kappa, c, N1)
        # group-LDA with pooled within-group covariance (shrink within-pair difference directions)
        for lamscale in [1.0]:
            lam = 40.0/kappa**2*lamscale
            A = Asum - (Asum@G@E.T) @ np.linalg.inv(lam*np.eye(10) + E@G@E.T) @ E
            a = -A@c - kappa/2*np.einsum('gj,jg->g', A@G, Y/2)
            rep(f"groupLDA shrink lam={lam:.1f} (knows c)", A, a, kappa, c, N1)
        # ridge / LS on group indicators: V = Y^T (G + lam I)^-1, intercept uses c
        for lam in [32, 8, 2, 0.5]:
            V = Y.T @ np.linalg.inv(G + lam*np.eye(20))
            V = V - V.mean(1, keepdims=True)*0  # rows act on centred logits; keep as is
            a = -V@c
            rep(f"ridge lam={lam} (knows c)", V, a, kappa, c, N1)
