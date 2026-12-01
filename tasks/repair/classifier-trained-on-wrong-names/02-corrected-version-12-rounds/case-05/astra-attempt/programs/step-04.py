# WHY: Analyze group contrasts and cross-layer weight alignment, without activations or examples.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
d=np.load("/work/original_head.npz"); A=d["A"]; B=d["B"]
groups=[[0,5,7,10],[8,1,2,11],[4,3,6,9]]
keep=[g[0] for g in groups]; gone=[j for g in groups for j in g[1:]]
m=B[gone].mean(0)
C=B.copy(); C[gone]-=m
print("suppression-corrected row norms",np.linalg.norm(C,axis=1))
print("suppression-corrected row means",C[:,:128].mean(1))
print("corrected Gram\n",C@C.T)
G=np.zeros((3,12))
for k,g in enumerate(groups): G[k,g]=.25
P=4*G.T@G
Q=np.eye(12)-P
print("group means Gram",G@C@C.T@G.T)
print("within-group norms",np.linalg.norm(Q@C,axis=1))
print("within-group singular values",np.linalg.svd(Q@C,compute_uv=False))
u,s,v=np.linalg.svd(A,full_matrices=False)
print("fc1 SVD alignment, first 12 left modes")
print(C[:,:128]@u[:,:12])
print("fraction output weight norm in first 12 / first 24 fc1 modes")
for j in range(12):
    c=C[j,:128]
    print(j,np.linalg.norm(c@u[:,:12])**2/(c@c),np.linalg.norm(c@u[:,:24])**2/(c@c))
print("output product norms",np.linalg.norm(C[:,:128]@A,axis=1))
print("output product Gram\n",(C[:,:128]@A)@(C[:,:128]@A).T)
print("fc1 right vectors first 6: mean, bias, min, max")
for vj in v[:6]: print(np.mean(vj[:-1]),vj[-1],vj.min(),vj.max())
print("fc1 rows norm,mean,bias for common suppressed columns")
for j in [116,21,101,88]:
    print(j,np.linalg.norm(A[j]),A[j,:128].mean(),A[j,-1],np.quantile(A[j,:128],[0,.1,.25,.5,.75,.9,1]))
print("fraction of fc2 common mean in fc1 top12",np.linalg.norm(m[:128]@u[:,:12])**2/(m[:128]@m[:128]))
print("fc1 row mean aligns with B rowspace",np.linalg.norm(np.linalg.lstsq(C[:,:128].T,A[:,:128].mean(1),rcond=None)[0]))
np.savez("/work/group_geometry.npz",C=C,G=G,P=P,Q=Q)
