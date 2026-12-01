# WHY: Solve weight-only moment identities using conv1_w and stored BN arrays.
# This does not evaluate a network or use examples, outputs, or EXECUTE results.
import numpy as np
from scipy.optimize import least_squares
D = np.load("/work/source_arrays.npz")
F = D["conv1_w"].reshape(96,12)
v = D["bn1_var"]
m = D["bn1_mean"]
H = np.array([[1,1,1,1],[1,-1,1,-1],[1,1,-1,-1],[1,-1,-1,1]],dtype=float)/2
T = np.kron(np.eye(3),H)
B = (F@T.T).reshape(96,3,4).transpose(0,2,1)
pairs = [(i,j) for i in range(3) for j in range(i,3)]
X = np.stack([B[:,s,i]*B[:,s,j]*(1 if i==j else 2)
              for s in range(4) for i,j in pairs],axis=1)
theta = np.linalg.lstsq(X/v[:,None], np.ones(96), rcond=None)[0]
S = np.zeros((4,3,3))
for s in range(4):
    for t,(i,j) in enumerate(pairs):
        S[s,i,j]=S[s,j,i]=theta[6*s+t]
print("moment design rank/condition:",np.linalg.matrix_rank(X),np.linalg.cond(X/v[:,None]))
print("raw spatial-mode covariance eigenvalues:\n",np.linalg.eigvalsh(S))
pred=X@theta
print("relative moment residual quantiles:", np.quantile((pred-v)/v,[0,.1,.5,.9,1]))
print("raw spatial-mode colour covariances:\n",S)

# PSD-constrained log-moment refinement uses only supplied weight arrays.
lo = np.tril_indices(3)
init=[]
for s in range(4):
    e,u=np.linalg.eigh(S[s])
    sp=(u*np.maximum(e,1e-5))@u.T
    init.extend(np.linalg.cholesky(sp)[lo])
def unpack(z):
    out=np.zeros((4,3,3))
    for s in range(4):
        L=np.zeros((3,3));L[lo]=z[6*s:6*s+6]
        out[s]=L@L.T
    return out
def residual(z):
    ss=unpack(z)
    vv=np.einsum("osc,scd,osd->o",B,ss,B)
    return np.log(np.maximum(vv,1e-15)/v)
opt=least_squares(residual,init,max_nfev=500,ftol=1e-12,xtol=1e-12,gtol=1e-12)
S=unpack(opt.x)
Vh=np.zeros((12,12))
for s in range(4):
    ids=np.arange(3)*4+s
    Vh[np.ix_(ids,ids)]=S[s]
Sigma=T.T@Vh@T
# Spatially stationary mean identity.
Fdc=F.reshape(96,3,4).sum(axis=2)
mu_rgb=np.linalg.lstsq(Fdc/np.sqrt(v[:,None]),m/np.sqrt(v),rcond=None)[0]
mu=np.repeat(mu_rgb,4)
print("PSD-refined spatial-mode covariance matrices:\n",S)
print("PSD-refined eigenvalues:\n",np.linalg.eigvalsh(S))
print("RMS log-moment residual:",np.sqrt(np.mean(residual(opt.x)**2)))
print("inferred standardised RGB mean:",mu_rgb)
print("mean residual RMS in BN standard-deviation units:",
      np.sqrt(np.mean((F@mu-m)**2/v)))
print("inferred per-pixel RGB covariance:\n",Sigma[np.ix_([0,4,8],[0,4,8])])
np.savez("/work/patch_moments.npz",Sigma=Sigma,mu=mu,modes=S,H=H)
