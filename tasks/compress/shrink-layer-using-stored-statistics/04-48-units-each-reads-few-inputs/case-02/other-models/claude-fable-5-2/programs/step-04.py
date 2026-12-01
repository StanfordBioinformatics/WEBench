# WHY: weights-only accuracy check of Cov(h) entries for the highly correlated hidden-unit pairs (|rho| near 1): look for parallel rows of W1, compare quadrature orders, the exact comonotone (rho=1) closed form, and scipy's bivariate normal CDF. No network is run on any input.
import numpy as np
from scipy.special import erfc
from scipy.stats import multivariate_normal

A = {k: np.array(W[k]) for k in W}
W1,b1,m1,v1,g1,be1 = [A[k] for k in ['W1','b1','m1','v1','g1','be1']]
W2,b2,m2,v2,g2,be2 = [A[k] for k in ['W2','b2','m2','v2','g2','be2']]
law = np.load('/work/law.npz'); Sig = law['Sigma']
st = np.load('/work/stats.npz'); K = st['K']
n1 = 48
SQ2 = np.sqrt(2.0)
Qf = lambda x: 0.5*erfc(x/SQ2)
phi = lambda x: np.exp(-0.5*x*x)/np.sqrt(2*np.pi)
a = np.abs(g1); t = -be1/a
e = phi(t) - t*Qf(t)
C = W1@Sig@W1.T; d = np.diag(C); R = C/np.sqrt(np.outer(d,d))
iu = np.triu_indices(n1, 1)
rho = R[iu]
# cosine between rows of W1 (exactly parallel rows?)
Wn = W1/np.linalg.norm(W1,axis=1,keepdims=True)
cosW = (Wn@Wn.T)[iu]
order = np.argsort(-np.abs(rho))[:14]
def F_closed(h,k,r,NQ):
    xg, wg = np.polynomial.legendre.leggauss(NQ); xh=(xg+1)/2
    r = min(max(r,-1+1e-12),1-1e-12)
    th = np.arcsin(r); theta = th*xh
    Lo = Qf(h)*Qf(k) + (np.exp(-(h*h+k*k-2*h*k*np.sin(theta))/(2*np.cos(theta)**2))@wg)*th/(4*np.pi)
    sr2 = 1-r*r; sr=np.sqrt(sr2)
    return (r+h*k)*Lo - k*phi(h)*Qf((k-r*h)/sr) - h*phi(k)*Qf((h-r*k)/sr) + sr/(2*np.pi)*np.exp(-(h*h-2*r*h*k+k*k)/(2*sr2)), Lo
print(" i  j   1-|rho|      cos(w_i,w_j)   K_ij(stored)     K_ij(NQ=64)      K_ij(NQ=2000)    K_comonotone(rho=1)  L_quad2000 vs scipy")
for idx in order:
    i, j = iu[0][idx], iu[1][idx]
    h, k, r = t[i], t[j], rho[idx]
    F64,_ = F_closed(h,k,r,64); F2k,L2k = F_closed(h,k,r,2000)
    mx = max(h,k)
    Fco = (1+h*k)*Qf(mx) + (mx-h-k)*phi(mx)   # exact value if rho were exactly +1
    rc = min(max(r,-1+1e-12),1-1e-12)
    Ls = multivariate_normal(mean=[0,0], cov=[[1,rc],[rc,1]], allow_singular=True).cdf([-h,-k])
    print(f"{i:2d} {j:2d}  {1-abs(r):.3e}   {cosW[idx]:+.12f}  {K[i,j]:.12e} {a[i]*a[j]*(F64-e[i]*e[j]):.12e} {a[i]*a[j]*(F2k-e[i]*e[j]):.12e} {a[i]*a[j]*(Fco-e[i]*e[j]):.12e}  {L2k:.10f} {Ls:.10f}")
print("sign of rho for these pairs:", np.sign(rho[order]))
print("row norms of W1 (sorted):", np.sort(np.linalg.norm(W1,axis=1))[:8])
print("v1 sorted (first 8):", np.sort(v1)[:8])
# rows of W1 exactly proportional?
for idx in order[:6]:
    i, j = iu[0][idx], iu[1][idx]
    ratio = W1[i]/W1[j]
    print(f"rows {i},{j}: ratio min/max = {ratio.min():.6f}/{ratio.max():.6f}; t_i={t[i]:.4f} t_j={t[j]:.4f}")
# global cross-check of K with scipy-based L for all pairs is skipped if slow; do a random subset of 60 pairs
rng = np.random.default_rng(1)
sub = rng.choice(len(rho), 60, replace=False)
mxd = 0.0
for idx in sub:
    i, j = iu[0][idx], iu[1][idx]
    h, k, r = t[i], t[j], min(max(rho[idx],-1+1e-12),1-1e-12)
    Ls = multivariate_normal(mean=[0,0], cov=[[1,r],[r,1]], allow_singular=True).cdf([-h,-k])
    sr2 = 1-r*r; sr=np.sqrt(sr2)
    Fs = (r+h*k)*Ls - k*phi(h)*Qf((k-r*h)/sr) - h*phi(k)*Qf((h-r*k)/sr) + sr/(2*np.pi)*np.exp(-(h*h-2*r*h*k+k*k)/(2*sr2))
    mxd = max(mxd, abs(a[i]*a[j]*(Fs-e[i]*e[j]) - K[i,j]))
print("max |K_ij(scipy-L) - K_ij(stored)| over 60 random pairs:", mxd)
