# WHY: Inspect residual head-weight subspaces for evidence separating common drift from retained class structure.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
A=np.c_[W["fc1_w"],W["fc1_b"]]
B=np.c_[W["fc2_w"],W["fc2_b"]]
G=np.load("/work/head_geometry.npz");e=G["e"];P=G["P"];J=G["J"]
D=(np.eye(12)-np.outer(e,e))@J@B[:,:128]
u,s,v=np.linalg.svd(D,full_matrices=False)
Q=v[:10].T
R=A-Q@(Q.T@A)
uR,sR,vR=np.linalg.svd(R,full_matrices=False)
t=e@B[:,:128];m=B[:,:128].mean(0);k=B[[1,4,6],:128].mean(0)
print("residual A singular values",sR[:30])
print("residual A left modes dot t",t@uR[:,:15])
print("residual A left modes dot m",m@uR[:,:15])
print("residual A left modes dot k",k@uR[:,:15])
print("residual A right modes mean overlap",vR[:15,:128].sum(1)/np.sqrt(128))
print("t residual norm",np.linalg.norm(t-Q@(Q.T@t)))
print("m residual norm",np.linalg.norm(m-Q@(Q.T@m)))
print("t explained by all A left top modes")
uA,sA,vA=np.linalg.svd(A,full_matrices=False)
for r in [3,6,9,12,16,24,64]:
    print(r,np.sum((t@uA[:,:r])**2)/np.sum(t*t),
          np.sum((m@uA[:,:r])**2)/np.sum(m*m),
          np.sum((k@uA[:,:r])**2)/np.sum(k*k))
# Compare the geometry of removed-class contrasts and surviving-class contrasts in the learned fc1 subspace.
for r in [6,9,12,16,24]:
    T=B[:,:128]@uA[:,:r]
    F=(np.eye(12)-P)@T
    F=(np.eye(12)-np.outer(e,e))@F
    print("rank",r,"fine row norms",np.linalg.norm(F,axis=1))
