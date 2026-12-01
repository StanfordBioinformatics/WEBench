# WHY: Analyze inter-layer weight alignment and spectral structure; these are weight products, not network evaluations.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=190)
A=np.c_[W["fc1_w"],W["fc1_b"]]; B=W["fc2_w"]
u,s,v=np.linalg.svd(A,full_matrices=False)
np.savez("/work/head_geometry.npz",u=u,s=s,v=v)
for mode in ["raw","rowcenter","colcenter","doublecenter"]:
    C=B.copy()
    if mode in ["rowcenter","doublecenter"]: C-=C.mean(1,keepdims=True)
    if mode in ["colcenter","doublecenter"]: C-=C.mean(0,keepdims=True)
    print("\n",mode,"norm",np.linalg.norm(C,axis=1))
    print("energy in top k fc1 left directions")
    for k in [5,8,11,16,32]:
        print(k,np.sum((C@u[:,:k])**2,axis=1)/np.sum(C*C,axis=1))
    print("top12 coefficients\n",C@u[:,:12])
print("AA^T offdiag spread",np.std((A@A.T)[~np.eye(128,dtype=bool)]))
print("A positive/negative output-row weight mean alignments")
for j in range(12):
    x=B[j]; print(j, np.linalg.norm(x@A),np.linalg.norm((x-x.mean())@A))
print("bias correlations with row W2 means",np.corrcoef(W["fc2_b"],B.mean(1))[0,1])
