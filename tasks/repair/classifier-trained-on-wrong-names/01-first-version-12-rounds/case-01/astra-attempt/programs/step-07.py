# WHY: Fit a physically motivated, nonnegative drift model to weight statistics only and inspect its matrix-level effect.
import numpy as np
from scipy.optimize import least_squares
D=np.load("/work/source_weights.npz"); H=np.load("/work/geometry.npz")
A=D["fc1_w"]; B=D["fc2_w"]; q=H["q"]; T=H["T"]; L=H["L"]
r=A.sum(1); m=B.mean(0); y=q@B
special=np.array([47,108,123])
mask=np.ones(128,dtype=bool); mask[special]=False
X=np.c_[np.ones(128),r,m]
def residual(p):
    return np.maximum(X[mask]@p,0)-y[mask]
fit=least_squares(residual, [0.059,0.033,-0.635],
                  bounds=([-0.5,0,-10],[0.5,1,0]),
                  xtol=1e-13,ftol=1e-13,gtol=1e-13)
drift=np.maximum(X@fit.x,0)
drift[special]=y[special]
clean=B-np.outer(q,drift)
np.set_printoptions(precision=6,suppress=True,linewidth=160)
print("nonnegative drift coefficients",fit.x)
print("weight fit cost",np.dot(residual(fit.x),residual(fit.x)))
print("drift range,norm",drift.min(),drift.max(),np.linalg.norm(drift))
print("zero-drift columns",np.where(drift==0)[0])
print("corrected q weight mean,std,norm", (q@clean).mean(), (q@clean).std(),np.linalg.norm(q@clean))
print("target contrast norms",np.linalg.norm(T.T@clean,axis=1))
print("lost contrast norms",np.linalg.norm(L.T@clean,axis=1))
print("target contrast through-fc1 norms",np.linalg.norm(T.T@clean@A,axis=1))
print("residual q singular overlap")
u,s,v=np.linalg.svd(A,full_matrices=False)
print([(k, np.linalg.norm(q@clean@u[:,:k])**2/np.linalg.norm(q@clean)**2) for k in [3,6,9,12]])
for lo,hi in [(-10,-2),(-2,0),(0,2),(2,10)]:
    ix=mask&(r>=lo)&(r<hi)
    print("sum interval",lo,hi,"drift mean",drift[ix].mean(),"residual mean",((q@clean)[ix]).mean())
np.savez("/work/nonnegative_drift.npz",drift=drift, coefficients=fit.x, clean=clean, special=special)
