# WHY: Use a box-wide LP relaxation to certify inactive second-layer units; inspect weight-only cancellation identities.
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix,vstack,hstack,eye
w=np.load("/work/source_weights.npz");c=np.load("/work/canonical.npz")
R,A,D,L,U=[c[k] for k in ["R","A","D","L","U"]]
n=len(R); t=U/(U-L)
# r>=R_x x+R_b and r<= t*(R_x x+R_b-L).
M=vstack([hstack([csr_matrix(R[:,:12]),-eye(n)]),
          hstack([csr_matrix(-t[:,None]*R[:,:12]),eye(n)])],format="csr")
rhs=np.r_[-R[:,-1],t*(R[:,-1]-L)]
bounds=list(zip(w["lo"],w["hi"]))+list(zip(np.zeros(n),U))
sus=np.where(np.sum(A>0,axis=1)<10)[0]
lpupper=np.full(768,np.inf); lplower=np.full(768,-np.inf)
for j in sus:
    r=linprog(-np.r_[D[j,:12],A[j]],A_ub=M,b_ub=rhs,bounds=bounds,method="highs")
    assert r.success,r.message
    lpupper[j]=-r.fun+D[j,-1]
    print("LP upper",j,lpupper[j])
for i,j in [(249,366),(40,397)]:
    f=np.c_[A,D];p=np.flatnonzero(f[i])[0];s=f[j,p]/f[i,p]
    diff=f[j]-s*f[i]
    print("second pair",i,j,"scale",s,"output weights",w["W3"][0,[i,j]],"residual weighted",w["W3"][0,i]+s*w["W3"][0,j])
    print("canonical differences",[(int(k),float(diff[k])) for k in np.flatnonzero(diff)])
    rr=w["W2"][j]-s*w["W2"][i]
    print("raw difference nz",len(np.flatnonzero(rr)),"bias difference",w["b2"][j]-s*w["b2"][i])
np.savez("/work/lp_bounds.npz",upper=lpupper,lower=lplower)
