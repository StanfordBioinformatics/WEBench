# WHY: compute Cov(h) under the recovered law in closed form, then build the population-optimal rank-12 replacement (PCA projection of the output covariance D W2 K W2^T D), write the candidate file, and print the analytically predicted relative error vs the gate. Weights-only computation; no network is run on any input.
import numpy as np
from scipy.special import erfc

A = {k: np.array(W[k]) for k in W}
W1,b1,m1,v1,g1,be1 = [A[k] for k in ['W1','b1','m1','v1','g1','be1']]
W2,b2,m2,v2,g2,be2 = [A[k] for k in ['W2','b2','m2','v2','g2','be2']]
gate = float(A['gate'][0]); r = int(A['rank'][0])
law = np.load('/work/law.npz'); Sig = law['Sigma']; mu = law['mu']
n1 = 48
SQ2 = np.sqrt(2.0)
Qf = lambda x: 0.5*erfc(x/SQ2)
phi = lambda x: np.exp(-0.5*x*x)/np.sqrt(2*np.pi)
a = np.abs(g1); t = -be1/a
e = phi(t) - t*Qf(t)
Eh = a*e
varh = a**2*((1+t**2)*Qf(t) - t*phi(t) - e**2)
iu = np.triu_indices(n1, 1)
ti = t[iu[0]]; tj = t[iu[1]]
aij = a[iu[0]]*a[iu[1]]; eij = e[iu[0]]*e[iu[1]]
QQ = Qf(ti)*Qf(tj)
xg, wg = np.polynomial.legendre.leggauss(160); xh = (xg+1)/2
def covh(R):
    rho = np.clip(R[iu], -1+1e-12, 1-1e-12)
    th = np.arcsin(rho); theta = th[:,None]*xh[None,:]
    s = np.sin(theta); c2 = np.cos(theta)**2
    Lo = QQ + (np.exp(-(ti[:,None]**2 + tj[:,None]**2 - 2*ti[:,None]*tj[:,None]*s)/(2*c2))@wg)*th/(4*np.pi)
    sr2 = 1-rho**2; sr = np.sqrt(sr2)
    F = (rho + ti*tj)*Lo - tj*phi(ti)*Qf((tj-rho*ti)/sr) - ti*phi(tj)*Qf((ti-rho*tj)/sr) + sr/(2*np.pi)*np.exp(-(ti**2 - 2*rho*ti*tj + tj**2)/(2*sr2))
    K = np.zeros((n1,n1)); K[iu] = aij*(F - eij); K = K + K.T
    K[np.diag_indices(n1)] = varh
    return K
C = W1@Sig@W1.T
d = np.diag(C)
print("max rel |diag(C)-v1|:", np.abs(d/v1-1).max())
R = C/np.sqrt(np.outer(d,d))
off = R[iu]
print("z1 correlations: max |rho| off-diag:", np.abs(off).max(), " count |rho|>0.99:", (np.abs(off)>0.99).sum(), " count |rho|>0.999:", (np.abs(off)>0.999).sum())
K = covh(R)
print("max rel |diag(W2 K W2^T) - v2|:", np.abs(np.einsum('ji,il,jl->j', W2, K, W2)/v2-1).max())
ek = np.linalg.eigvalsh(K)
print("eig K (min, max):", ek.min(), ek.max())
print("eig K sorted desc (first 16):", ek[::-1][:16])
D = g2/np.sqrt(v2)
Cy = (D[:,None]*W2)@K@(W2.T*D[None,:])      # output covariance, 96x96
Cy = (Cy+Cy.T)/2
lam, Avec = np.linalg.eigh(Cy)
lam = lam[::-1]; Avec = Avec[:, ::-1]
tot = lam.sum()
print("trace Cov(y) =", tot, " sum g2^2 =", (g2**2).sum())
print("output-covariance eigenvalues (first 20):", lam[:20])
print("cumulative tail fraction after k comps:", {k: float(lam[k:].sum()/tot) for k in [1,2,4,6,8,10,11,12,13,14,16,20]})
A12 = Avec[:, :r]
U = A12/D[:,None]
V = (A12.T*D[None,:])@W2
P = U@(A12.T*D[None,:])
bnew = m2 - U@(V@Eh)
# predicted population error for this candidate (general formula incl. bias term)
E = (U@V - W2)
num = np.trace((D[:,None]*E)@K@(E.T*D[None,:])) + np.sum((D*(E@Eh + bnew - b2))**2)
print("predicted population relative error (optimal rank-12):", num/tot, " gate:", gate, " ratio gate/pred:", gate/(num/tot))
# comparisons: plain truncated SVD of W2, and D-weighted SVD without input covariance
def pred_err(UV, bb):
    E = UV - W2
    return (np.trace((D[:,None]*E)@K@(E.T*D[None,:])) + np.sum((D*(E@Eh + bb - b2))**2))/tot
u,s,vt = np.linalg.svd(W2, full_matrices=False)
UVp = (u[:,:r]*s[:r])@vt[:r]
print("predicted error, plain SVD of W2 (mean-matched bias):", pred_err(UVp, b2 + (W2-UVp)@Eh))
u,s,vt = np.linalg.svd(D[:,None]*W2, full_matrices=False)
UVd = ((u[:,:r]*s[:r])@vt[:r])/D[:,None]
print("predicted error, D-weighted SVD (mean-matched bias):", pred_err(UVd, b2 + (W2-UVd)@Eh))
print("max|U|, max|V|, max|b|:", np.abs(U).max(), np.abs(V).max(), np.abs(bnew).max())
np.savez('/work/answer.npz', U=U.astype(np.float64), V=V.astype(np.float64), b=bnew.astype(np.float64))
np.savez('/work/stats.npz', K=K, Eh=Eh, Cy=Cy, lam=lam, Avec=Avec, D=D)
print("saved /work/answer.npz, shapes:", U.shape, V.shape, bnew.shape)
