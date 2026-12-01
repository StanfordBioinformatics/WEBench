# WHY: Compare group and class contrasts across first-layer spectral subspaces, without evaluating activations.
import numpy as np
d=np.load("/work/head_original.npz"); A=d["A"]; B=d["B"]
F=A[:,:128]; C=B[:,:128]
groups=np.array([[0,1,3,6],[4,5,9,11],[2,7,8,10]])
S=C[groups[:,:3]].mean(1); T=C[groups[:,3]]
s=S.mean(0); t=T.mean(0); Sc=S-s; Tc=T-t
u,sv,v=np.linalg.svd(F,full_matrices=False)
Q=C[groups[:,:3]].copy(); Q-=Q.mean(1,keepdims=True); Q=Q.reshape(9,128)
np.set_printoptions(precision=4,suppress=True,linewidth=150)
for k in [2,3,4,6,8,10,12,16,24,32,64,128]:
    Sp=Sc@u[:,:k]; Tp=Tc@u[:,:k]; Qp=Q@u[:,:k]
    print("k",k,"S2/T2/Q2", np.linalg.norm(Sp)**2,np.linalg.norm(Tp)**2,np.linalg.norm(Qp)**2,
          "amp",np.sum(Sp*Tp)/np.sum(Sp*Sp),
          "cos",np.sum(Sp*Tp)/np.linalg.norm(Sp)/np.linalg.norm(Tp))
print("singular values of within-suppressed contrasts",np.linalg.svd(Q,compute_uv=False))
print("alignment of mean first-layer direction with output groups")
fm=F.mean(1)
for x in [s,t,t-s]:
    print(x@fm/np.linalg.norm(x)/np.linalg.norm(fm))
print("Fc1 column correlations with rank-1 rowmean part:")
svdmean = F.mean(1)@F/(F.mean(1)@F.mean(1))
print("column coeff quantiles",np.quantile(svdmean,[0,.1,.25,.5,.75,.9,1]))
print("column coeff correlation with conv6 bias",np.corrcoef(svdmean,W["conv6_b"])[0,1])
print("current fc1 row-mean correlation to corrected fc2 properties")
B0=C.copy()
B0[groups[:,:3].ravel()]-=s
B0[groups[:,3]]-=t
for name,z in [("max",B0.max(0)),("positive mass",np.maximum(B0,0).sum(0)),("norm",np.linalg.norm(B0,axis=0)),("target centered norm",np.linalg.norm(Tc,axis=0)),("supp norm",np.linalg.norm(Q,axis=0))]:
    print(name,np.corrcoef(fm,z)[0,1],np.corrcoef(np.linalg.norm(F,axis=1),z)[0,1])
print("doubly centered fc2 Gram",B0@B0.T)
