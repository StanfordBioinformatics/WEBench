# WHY: Compare the damaged head Gram matrix with the unchanged trunk's filter
# Gram matrix, and measure residual singular spikes using weights only.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=190)
A=W["fc1_w"]; B=W["fc2_w"]; C=W["conv6_w"].reshape(128,-1)
Cn=C/np.linalg.norm(C,axis=1)[:,None]
ev,Q=np.linalg.eigh(Cn@Cn.T); ev=ev[::-1]; Q=Q[:,::-1]
print("C eigenvalues vs A energies, mean-direction overlap")
print(np.column_stack([ev[:24], np.sum((A@Q[:,:24])**2,axis=0),Q[:,:24].mean(0)*np.sqrt(128)]))
print("A within top12 C Gram")
print(Q[:,:12].T@A.T@A@Q[:,:12])
print("B*A on C top12")
print((B-B.mean(0))@A@Q[:,:12])
for n in [6,8,10,12,16,24,32]:
    E=A-(A@Q[:,:n])@Q[:,:n].T
    u,s,v=np.linalg.svd(E,full_matrices=False)
    print("residual rank",n,"spectrum",s[:16])
    print("top right means",v[:6].mean(1)*np.sqrt(128))
    print("top left B projections",(B-B.mean(0))@u[:,:3])
# Use centered fc1 row filters as a separate structural reference.
Ac=A-A.mean(1,keepdims=True)
u,s,v=np.linalg.svd(Ac,full_matrices=False)
print("A centered left vs B output discarded norms")
for n in [6,8,10,12,16]:
    E=B-(B@u[:,:n])@u[:,:n].T
    print(n,np.linalg.norm(E,axis=1),E.mean(1))
