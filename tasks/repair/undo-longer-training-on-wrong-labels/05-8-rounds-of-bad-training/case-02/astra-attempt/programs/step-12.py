# WHY: Measure fine-grained contrast gains relative to frozen-trunk geometry, without evaluating any network behavior.
import numpy as np
from scipy.linalg import orth, helmert
np.set_printoptions(precision=5,suppress=True,linewidth=180)
H=np.load("/work/joint_weight_head.npz");A=H["A"][:,:128];B=H["B"][:,:128]
C=W["conv6_w"].reshape(128,-1);K=C@C.T
active=[2,4,5,6,9,11]
Q=np.load("/work/mean_drift_geometry.npz")["Q"]
control=orth(np.c_[B[active].T,Q,np.ones(128)])
Pc=np.eye(128)-control@control.T
E=np.r_[helmert(3)@B[[0,1,7]],helmert(3)@B[[3,8,10]]]
Uc=orth(Pc@E.T)
inputP=np.eye(128)-np.ones((128,128))/128
Az=A@inputP
D=Uc.T@Az
print("cat contrast singular values",np.linalg.svd(Pc@E.T,compute_uv=False))
print("cat subspace dimension",Uc.shape[1])
print("cat incoming contrast singular values",np.linalg.svd(D,compute_uv=False))
def measurements(U):
    D=U.T@Az
    _,ss,V=np.linalg.svd(D,full_matrices=False)
    gainA=np.linalg.norm(V@Az.T,axis=1)
    gainC=np.sqrt(np.einsum("ij,ij->i",V@K,V))
    return ss,gainA,gainC,gainA/gainC
print("cat measures (projected A singulars, A-direction gain, trunk gain, ratio)")
for x in measurements(Uc):print(x)
# Reference: fine-grained dog contrasts, with shared class-group components removed.
groups=np.array([B[[0,1,4,7]].mean(0),B[[2,3,8,10]].mean(0),B[[5,6,9,11]].mean(0)])
other=orth(np.c_[groups.T,np.ones(128),Q])
Ud=orth((np.eye(128)-other@other.T)@(helmert(4)@B[[5,6,9,11]]).T)
print("dog measures")
for x in measurements(Ud):print(x)
print("protected output dot contrast max",np.max(np.abs(B[active]@Uc)))
print("contrast / first correction dot max",np.max(np.abs(Q.T@Uc)))
np.savez("/work/contrast_geometry.npz",Uc=Uc,Ud=Ud,inputP=inputP,
         cat_ratio=measurements(Uc)[3],dog_ratio=measurements(Ud)[3])
