
import numpy as np
D = np.load("/work/source_data.npz")
T = np.load("/work/stats.npz")
C, S, m = T["C"], T["S"], T["mean"]
mu = D["mu"]
pairs = D["planes"].astype(int)
order = pairs.ravel()
Ci = np.linalg.inv(C)[np.ix_(order,order)]
Sp = S[np.ix_(order,order)]
mp, mup = m[order], mu[order]
n = len(D["deploy_x"])
lim = 4*np.pi/9
lo = np.r_[np.full(6,-lim),np.full(6,-.4),np.full(12,-1.5)]
hi = -lo

def transform(p):
    A = np.zeros((12,12))
    for b,ij in enumerate(pairs):
        c,s = np.cos(p[b]), np.sin(p[b])
        A[np.ix_(ij,ij)] = np.exp(p[6+b])*np.array([[c,-s],[s,c]])
    return A

def potential(p, grad=True):
    c,s = np.cos(p[:6]),np.sin(p[:6])
    g = np.exp(-p[6:12])
    B = np.zeros((12,12))
    j = 2*np.arange(6)
    B[j,j] = g*c
    B[j,j+1] = g*s
    B[j+1,j] = -g*s
    B[j+1,j+1] = g*c
    M = B@Sp@B.T
    v = B@(mp-p[12:][order])
    q = v-mup
    cq = Ci@q
    f = .5*n*(4*p[6:12].sum() + np.sum(Ci*M) + q@cq)
    if not grad:
        return f
    H = M@Ci
    # Jv = [-v_second, v_first].
    gg = np.empty(24)
    gg[:6] = -n*(H[j,j+1]-H[j+1,j] - v[j+1]*cq[j] + v[j]*cq[j+1])
    gg[6:12] = n*(2-H[j,j]-H[j+1,j+1]-v[j]*cq[j]-v[j+1]*cq[j+1])
    gb = -n*(B.T@cq)
    gg[12+order] = gb
    return f,gg
