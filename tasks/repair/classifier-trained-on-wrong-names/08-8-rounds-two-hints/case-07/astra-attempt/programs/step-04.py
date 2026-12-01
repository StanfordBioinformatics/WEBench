# WHY: Test a weight-geometry prior for full versus partial removal of the shared fc2 direction; this does not evaluate network behavior.
import numpy as np
np.set_printoptions(precision=7,suppress=True)
B=np.asarray(W["fc2_w"])
lost=np.flatnonzero(np.asarray(W["mislabel_matrix"]).sum(1))
kept=np.setdiff1d(np.arange(12),lost)
L=B[lost].mean(0); Lc=L-L.mean()
Kmean=B[kept].mean()
for t in [0,.25,.5,.75,1,1.25,1.5,2]:
    C=B.copy()
    C[lost]-=L.mean()+t*Lc
    C[kept]-=Kmean
    q=np.sum((C-C.mean(1,keepdims=True))**2,axis=1)
    m=C.mean(1)
    X=np.column_stack([np.ones(12),q])
    fit=np.linalg.lstsq(X,m,rcond=None)[0]
    residual=m-X@fit
    print("centered shared-vector scale",t,"norm/mean slope",fit[1],
          "residual rms",np.sqrt(np.mean(residual**2)),
          "lost vs kept mean squared norm",q[lost].mean(),q[kept].mean())
# Solve the same within-lost weight-only relation analytically.
C=B-B.mean(1,keepdims=True)
q=np.sum(C[lost]**2,axis=1)
p=C[lost]@Lc
X=np.column_stack([np.ones(len(lost)),q,p])
fit=np.linalg.lstsq(X,B[lost].mean(1),rcond=None)[0]
print("within-lost norm/mean coefficients",fit)
print("implied shared scale", -fit[2]/(2*fit[1]))
A=np.asarray(W["fc1_w"])
r=A.mean(1); Ac=A-r[:,None]
noise_mean_variance=np.sum(Ac**2)/(A.shape[0]*(A.shape[1]-1)*A.shape[1])
print("fc1 observed mean variance",r.var())
print("fc1 exchangeable-weight mean variance",noise_mean_variance)
print("fc1 row-mean shrinkage estimate",1-noise_mean_variance/r.var())
