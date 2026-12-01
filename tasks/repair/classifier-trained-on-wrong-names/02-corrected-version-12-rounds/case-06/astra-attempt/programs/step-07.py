# WHY: Analyze a specified common-mode projection repair using weight norms and cross-layer products only.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
A=np.c_[W["fc1_w"],W["fc1_b"]]
B=np.c_[W["fc2_w"],W["fc2_b"]]
lost=np.array([0,1,2,3,4,5,6,7,11]); kept=np.array([8,9,10])
d=np.maximum(-B[lost].mean(0),0)
n=d/np.linalg.norm(d)
R=B-np.outer(B@n,n)
print("Suppression direction norm:",np.linalg.norm(d))
print("Projection coefficients by class:",-(B@d)/(d@d))
print("Edited-row norm:",np.linalg.norm(R,axis=1))
print("Edited-row weight means:",R[:,:128].mean(1))
print("Edited biases:",R[:,-1])
print("Removed-row mean norm, before/after:",np.linalg.norm(B[lost].mean(0)),np.linalg.norm(R[lost].mean(0)))
print("Remaining kept-minus-removed norm:",np.linalg.norm(R[kept].mean(0)-R[lost].mean(0)))
print("Edit singular values:",np.linalg.svd(R-B,compute_uv=False))
print("Edited centered singular values:",np.linalg.svd(R-R.mean(0),compute_uv=False))
u,s,v=np.linalg.svd(A,full_matrices=False)
print("Head class-contrast energy in first-layer top modes:")
for name,T in [("source",B),("projection",R)]:
    Q=T[:,:128]-T[:,:128].mean(0)
    print(name,[(k,np.linalg.norm(Q@u[:,:k])**2/np.linalg.norm(Q)**2) for k in [3,8,12,24]])
D=np.load("/work/drift_analysis.npz")
s_proj=(R[kept].mean(0)-R[lost].mean(0))[:128]
s_rob=D["contrast"]-D["robust_drift"]
q=B[kept,:128].mean(0)
print("Contrast-estimator Gram (projection, robust, retained mean):")
S=np.array([s_proj,s_rob,q])
print(S@S.T)
print("First-layer change: zero.")
np.savez("/work/projection_design.npz",A=A,B=B,R=R,n=n)
