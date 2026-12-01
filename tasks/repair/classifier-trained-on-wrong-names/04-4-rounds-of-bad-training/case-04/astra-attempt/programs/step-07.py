# WHY: Analyze coupled weight drift through two-dimensional Gram matrices, not network behavior.
import numpy as np
w=np.load("/work/supplied.npz"); A=w["fc1_w"]; B=w["fc2_w"]
z=np.load("/work/subspaces.npz"); Q=z["Q"]; N=z["N"]
e=Q.sum(0)/np.sqrt(3)
y=A.mean(1); y=y-y.mean()
Br=B-B.mean(1,keepdims=True); d=e@Br
Ac=A-A.mean(1,keepdims=True)
np.set_printoptions(precision=6,suppress=True,linewidth=180)
X=np.array([y/y.std(),d/d.std()])
C=X@X.T/128
L=(X@Ac)@(X@Ac).T/128
print("standardized two-direction Gram",C)
print("centered-first-layer metric Gram",L)
print("alignment ratios y,d",np.diag(L))
from scipy.linalg import eigh
ev,E=eigh(L,C)
print("generalized eigenvalues",ev,"directions (columns in standardized y,d basis)\n",E)
rho=C[0,1]
lam,R=np.linalg.eigh(C)
T=R@np.diag(lam**-.5)@R.T
print("correlation whitening matrix",T)
# Keep each corrected variance at the residual variance in the one-sided interpretation.
factor=np.sqrt(1-rho*rho)
for name,T0 in [
    ("first-layer-only decorrelation",np.array([[1,-rho],[0,factor]])),
    ("output-only decorrelation",np.array([[factor,0],[-rho,1]])),
    ("symmetric decorrelation",factor*T)
]:
    Y=T0@X
    print(name,"\ntransform",T0,"\nnew Gram",Y@Y.T/128,
          "\nalignment ratios",np.linalg.norm(Y@Ac,axis=1)**2/np.linalg.norm(Y,axis=1)**2)
    print("transformation in unstandardized y,d basis",
          np.diag([y.std(),d.std()])@T0@np.diag([1/y.std(),1/d.std()]))
print("unaffected individual donor contrast alignment ratios",
      np.linalg.norm(N@Br@Ac,axis=1)**2/np.linalg.norm(N@Br,axis=1)**2)
print("average random-direction metric",np.linalg.norm(Ac)**2/128)
# Orthogonalized receiving contrast versus first-layer mean.
dr=d-y*(d@y)/(y@y)
print("output contrast remaining after projecting off first-layer mean:",
      "norm",np.linalg.norm(dr),"alignment",np.linalg.norm(dr@Ac)**2/(dr@dr))
