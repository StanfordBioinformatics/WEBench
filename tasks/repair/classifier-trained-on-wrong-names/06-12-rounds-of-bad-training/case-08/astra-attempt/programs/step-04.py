# WHY: Locate weight-defined common suppression units and estimate coarse-group amplification by least squares between weight matrices only.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
A=np.c_[W["fc1_w"],W["fc1_b"]]
B=np.c_[W["fc2_w"],W["fc2_b"]]
keep=np.array([0,2,4]); lost=np.array([1,3,5,6,7,8,9,10,11])
groups=np.array([[0,3,5,8],[2,1,6,7],[4,9,10,11]])
F=B[:,:128]
r=A[:,:128].mean(1)
d=F[lost].mean(0); k=F[keep].mean(0)
generic=(F[keep].min(0)>0) & (F[keep].std(0)<.045)
idx=np.flatnonzero(generic)
print("common-positive units",idx)
print("unit, fc1mean, kept mean,std, lost mean,std, fc1 norm after mean removal")
for i in idx:
    print(i,r[i],k[i],F[keep,i].std(),d[i],F[lost,i].std(),np.linalg.norm(A[i,:128]-r[i]))
print("generic fc1 spectra:",np.linalg.svd(A[idx],compute_uv=False))
print("generic mean fc1 column quantiles",np.quantile(A[idx,:128].mean(0),[0,.1,.25,.5,.75,.9,1]))
print("other mean fc1",A[~generic,:128].mean(), "generic mean fc1",A[generic,:128].mean())
# Center the two label-status subsets to inspect breed and coarse-group contrasts.
C=B.copy()
C[lost]-=B[lost].mean(0)
C[keep]-=B[keep].mean(0)
M=np.stack([C[g[1:]].mean(0) for g in groups])
print("centered missing group means Gram:\n",M@M.T)
print("kept vs missing group means:\n",C[keep]@M.T)
T=C[keep]@np.linalg.pinv(M)
print("coarse coefficient map:",T)
print("coarse map eig",np.linalg.eigvals(T))
for metricname,G in [("fc2",np.eye(129)),("linear adjacent-layer",None)]:
    if G is not None:
        Q=M
        H=C
    else:
        Q=M[:,:128]@A
        H=C[:,:128]@A
    T2=H[keep]@np.linalg.pinv(Q)
    print(metricname,"coarse map",T2)
    # Use its coefficients back in fc2 parameter space.
    E=C.copy()
    E[keep] += M - T2@M
    print(metricname,"corrected row norms",np.linalg.norm(E,axis=1))
    print(metricname,"within-group row norms",np.stack([np.linalg.norm(E[g]-E[g].mean(0),axis=1) for g in groups]))
    print(metricname,"sink residual relative to missing centroid", np.linalg.norm(E[keep]-M,axis=1))
print("within-suppressed per-row norms",np.stack([np.linalg.norm(C[g[1:]]-C[g[1:]].mean(0),axis=1) for g in groups]))
