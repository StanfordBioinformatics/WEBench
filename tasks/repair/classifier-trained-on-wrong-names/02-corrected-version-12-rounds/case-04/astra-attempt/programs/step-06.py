# WHY: Compare algebraic repair designs and their retained weight-space contrasts.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=190)
A=np.c_[W["fc1_w"],W["fc1_b"]]
B=np.c_[W["fc2_w"],W["fc2_b"]]
dead=np.array([0,1,2,3,5,6,8,10,11]);live=np.array([4,7,9])
u,s,v=np.linalg.svd(B,full_matrices=False)
print("Full fc2 leading left singular vector",u[:,0])
print("Full fc2 leading right bias",v[0,-1])
print("fc1 spectrum overlap with fc2 leading right vector")
ua,sa,va=np.linalg.svd(A,full_matrices=False)
z=v[0,:128]; z=z/np.linalg.norm(z)
print("fc1 row-direction norm",np.linalg.norm(z@A))
print("fc1 top modes",z@ua[:,:16])
D={}
D["status_center"]=B.copy()
D["status_center"][dead]-=B[dead].mean(0)-B[live].mean(0)
D["zero_sum"]=B.copy()
D["zero_sum"][dead]-=B.sum(0)/len(dead)
D["svd_deflate"]=B-s[0]*np.outer(u[:,0],v[0])
D["spectral_status"]=D["status_center"].copy()
d=B[dead,:128].mean(0)-B[live,:128].mean(0)
D["spectral_status"][dead,:128]+= (d@ua[:,:8])@ua[:,:8].T
for name,C in D.items():
    C=C-C.mean(0)
    print("\n",name)
    print("row means",C[:,:128].mean(1))
    print("row norms",np.linalg.norm(C,axis=1))
    print("bias",C[:,-1])
    print("sv",np.linalg.svd(C,compute_uv=False))
    print("row weight-space products with fc1 row-sum direction",C[:,:128]@W["fc1_w"].sum(1))
    print("row dot positive fc1 row-sum weights",C[:,:128]@np.maximum(W["fc1_w"].sum(1),0))
    print("change norm",np.linalg.norm(C-B))
np.savez("/work/algebraic_designs.npz",**D)
