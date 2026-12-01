# WHY: Compare orthogonal group and within-group weight contrasts, using no inputs or network outputs.
import numpy as np
z=np.load("/work/heads.npz"); A,a,B,b=[z[k] for k in ("A","a","B","b")]
G=[[0,1,3,11],[2,8,10,4],[5,6,7,9]]
np.set_printoptions(precision=5,suppress=True,linewidth=160)
def measure(X,name):
    S=np.stack([X[g[:3]].mean(0) for g in G])
    T=np.stack([X[g[3]] for g in G])
    R=np.concatenate([X[g[:3]]-S[i] for i,g in enumerate(G)],axis=0)
    Sc=S-S.mean(0); Tc=T-T.mean(0); D=T-S
    e=np.sum(R*R)/6
    vs=np.sum(Sc*Sc)/3; vt=np.sum(Tc*Tc)/3; cov=np.sum(Sc*Tc)/3
    vg=vs-2*e/9
    print("\n",name)
    print("source residual class energy",e,"srcgroupvar",vs,"targetgroupvar",vt,"cross",cov,"healthy-group estimate",vg)
    print("target group slope",cov/max(vg,1e-12),"excess target energy",vt-cov**2/max(vg,1e-12))
    print("group source gram\n",Sc@Sc.T)
    print("group target/source cross\n",Tc@Sc.T)
    print("source-target D norm",np.linalg.norm(D,axis=1),"common",np.linalg.norm(D.mean(0)))
    print("D relation to sourcegroup",D@Sc.T)
    print("row norms centered",np.linalg.norm(X-X.mean(0),axis=1))
measure(B,"fc2")
measure(np.c_[B,b],"fc2 augmented")
measure(B@A,"fc2 x fc1")
# Weight-space directions only: no nonlinear activation calculation.
for k in [3,6,12]:
    U,s,V=np.linalg.svd(A,full_matrices=False)
    measure(B@U[:,:k],"fc2 projected onto leading "+str(k)+" fc1 left singular directions")
d=np.stack([B[g[3]]-B[g[:3]].mean(0) for g in G]).mean(0)
print("\ncommon-contrast correlations")
print("Amean,d",np.corrcoef(A.mean(1),d)[0,1])
print("d,source within-column standard deviation",
np.corrcoef(d,np.std(B[[0,1,2,3,5,6,7,8,10]],axis=0))[0,1])
