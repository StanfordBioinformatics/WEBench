# WHY: Analyze weight-only regression and class-contrast geometry to isolate shared damage.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=210,threshold=10000)
A=np.c_[W["fc1_w"],W["fc1_b"]]; F=W["fc2_w"].copy()
groups=[[0,5,6,9],[2,1,7,10],[4,3,8,11]]
m=A[:,:128].mean(1); C=np.zeros((3,12)); T=np.zeros((3,12))
for i,g in enumerate(groups):
    C[i,g[0]]=1; C[i,g[1:]]=-1/3; T[i,g]=.25
D=C@F
F0=F-F.mean(0)
print("fc2 centered-row correlations\n",np.corrcoef(F))
print("fc1 rowmean regression on output weights and intercept:")
Z=np.c_[np.ones(128),F0.T]
coef=np.linalg.lstsq(Z,m,rcond=None)[0]; print(coef)
print("R2",1-np.var(m-Z@coef)/np.var(m))
print("regressions of fc1 rowmean on merger contrasts (intercept + 3 contrasts):")
Z=np.c_[np.ones(128),D.T]; coef=np.linalg.lstsq(Z,m,rcond=None)[0]
print(coef, "resid std",np.std(m-Z@coef))
print("merger-contrast fc1 input profiles statistics and singular values")
P=np.linalg.lstsq(Z,A,rcond=None)[0]
print("profile row mean, std, range,bias:\n",np.c_[P[:,:128].mean(1),P[:,:128].std(1),P[:,:128].min(1),P[:,:128].max(1),P[:,-1]])
print("profile correlations\n",np.corrcoef(P[:,:128]))
print("profile singular values",np.linalg.svd(P[1:,:],compute_uv=False))
print("profile rows:\n",P)
s=np.linalg.svd(A[:,:128]-m[:,None],compute_uv=False)
print("fc1 row-centered singular spectrum",s[:20])
print("fc1 statistics by sorted rowmean (index,mean,bias,std,fc2std,contrast mean):")
Dmean=D.mean(0)
for j in np.argsort(m):
    print(j, np.round([m[j],A[j,-1],A[j,:128].std(),F[:,j].std(),Dmean[j]],5),
          "fc2",np.round(F[:,j],3))
np.savez("/work/head_geometry.npz", C=C,T=T,D=D,profile=P,rowmean=m)
