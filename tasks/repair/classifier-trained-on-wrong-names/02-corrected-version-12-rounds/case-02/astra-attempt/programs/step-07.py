# WHY: Inspect the proposed repair's weight geometry, without evaluating a network.
import numpy as np
z=np.load("/work/weights.npz"); q=np.load("/work/joint_design.npz")
A=q["A"]; B=q["B"]; a=q["a"]; b=q["b"]
G=[[0,1,4,7],[2,3,8,10],[5,6,9,11]]; T=[1,2,6]
np.set_printoptions(precision=4,suppress=True,linewidth=150)
print("New B @ A class row means", (B@A).mean(1))
print("New fc2 bias",b)
for g,t in zip(G,T):
    R=B[g]-B[g].mean(0)
    C=R@A
    print("group",g)
    print("within-group fc2 Gram",R@R.T)
    print("within-group weight-product Gram",C@C.T)
    print("weight-product row means",C.mean(1))
    print("fraction product norm in uniform input direction",np.sqrt(128)*np.abs(C.mean(1))/np.linalg.norm(C,axis=1))
# Healthy group strength inferred from donor weights compared with the trained group head.
source_group=z["fc2_w"][T]-z["fc2_w"][T].mean(0)
repaired_group=np.array([B[g].mean(0) for g in G])
print("source group Gram",source_group@source_group.T)
print("repaired group Gram",repaired_group@repaired_group.T)
print("group direction cosines",np.sum(source_group*repaired_group,axis=1)/(np.linalg.norm(source_group,axis=1)*np.linalg.norm(repaired_group,axis=1)))
print("least-squares group gain",np.sum(source_group*repaired_group)/np.sum(source_group**2))
print("new parameter extrema",A.min(),A.max(),a.min(),a.max(),B.min(),B.max(),b.min(),b.max())
