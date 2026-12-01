# WHY: Compare class and group weight geometry for the proposed repaired head; this is not a behavioral test.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
z=np.load("/work/conservative_design.npz")
A=z["A"][:,:128]; C=z["B"].copy()
keep=np.load("/work/monotone_contrast.npz")["keep"]
S=np.array([0,1,2,4,5,7,8,9,11]); T=np.array([3,6,10])
groups=[np.array([0,1,3,11]),np.array([5,6,7,9]),np.array([2,4,8,10])]
l=np.full(12,-.25);l[T]=.75
C[:,:128]+=l[:,None]*keep
H=np.stack([C[g,:128].mean(0) for g in groups])
E=C[:,:128]@A; F=H@A
proj=E@np.linalg.pinv(F)
print("Class effective weights projected on the three group centroids:")
print(proj)
print("Group-centroid Gram\n",F@F.T)
print("Class norms raw and composed:",np.linalg.norm(C[:,:128],axis=1),np.linalg.norm(E,axis=1))
for n,g in enumerate(groups):
    D=C[g,:128]-H[n]
    De=D@A
    parallel=(De@np.linalg.pinv(F))@F
    print("group",g)
    print("within-group raw norms",np.linalg.norm(D,axis=1))
    print("within-group composed norms",np.linalg.norm(De,axis=1))
    print("within-group coarse-projection norms",np.linalg.norm(parallel,axis=1))
    print("within-group Gram, composed\n",De@De.T)
# Estimate how target group directions differ from source group directions.
P=np.stack([C[np.setdiff1d(g,T),:128].mean(0) for g in groups])
Q=C[T,:128]
print("Q on P, effective-weight regression:\n",(Q@A)@np.linalg.pinv(P@A))
np.savez("/work/proposed_head.npz",A=z["A"],B=C)
