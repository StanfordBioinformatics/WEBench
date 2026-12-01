# WHY: Decompose output weights into suppression, group, and within-group components.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
A=np.c_[W["fc1_w"],W["fc1_b"]]
B=np.c_[W["fc2_w"],W["fc2_b"]]
groups=[[0,5,6,9],[1,2,10,7],[3,8,11,4]]
dead=[0,1,2,3,5,6,8,10,11]; live=[4,7,9]
C=B.copy()
C[dead]+=B[live].mean(0)-B[dead].mean(0)
C-=C.mean(0)
print("Equal-status centered output row means",C[:,:128].mean(1))
print("Equal-status row norms",np.linalg.norm(C,axis=1))
print("Equal-status row Gram\n",C@C.T)
print("Equal-status bias",C[:,-1])
u,s,v=np.linalg.svd(A,full_matrices=False)
for group in groups:
    D=C[group]-C[group].mean(0)
    print("group",group,"within-group Gram\n",D@D.T)
    print("within-group projections fc1 top 12\n",D[:,:128]@u[:,:12])
    print("within-group norms",np.linalg.norm(D,axis=1))
print("singular values of mean-centered fc2",np.linalg.svd(C,compute_uv=False))
print("fc1 variance captured by output row space")
q=np.linalg.qr(C[:,:128].T)[0][:,:11]
print(np.linalg.norm(q.T@A)**2/np.linalg.norm(A)**2)
print("per fc1 singular vector projection",np.sum((C[:,:128]@u[:,:16])**2,axis=0))
print("Top common suppressed columns: fc2 all class weights and fc1 norm")
ix=np.argsort(B[dead,:128].mean(0))[:15]
for i in ix:
    print(i,np.round(B[:,i],4))
