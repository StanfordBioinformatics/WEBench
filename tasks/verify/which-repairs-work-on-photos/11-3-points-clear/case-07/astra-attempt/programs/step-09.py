# WHY: Measure coupling between edit singular directions and output weights.
import numpy as np
z=np.load("/work/head_analysis.npz")
A,B,DA,DB=(z[k] for k in ("A","B","dA","dB"))
r=np.load("/work/reference_head.npz"); Ar,Br=r["A"],r["B"]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
for j in [0,2,3,4,5,6,7,9]:
    u,s,v=np.linalg.svd(DA[j],full_matrices=False)
    if v[0,:128].sum()<0: u[:,0]*=-1; v[0]*=-1
    C=A+DA[j]; D=B+DB[j]
    print("\n",j)
    print("B_source times left edit direction",B[:,:128]@u[:,0])
    print("B_repair times left edit direction",D[:,:128]@u[:,0])
    print("B_reference times left edit direction",Br[:,:128]@u[:,0])
    print("coupling norms",np.linalg.norm(B[:,:128]@u[:,0]),np.linalg.norm(D[:,:128]@u[:,0]))
    inds=np.argsort(np.abs(u[:,0]))[-5:]
    print("most changed hidden units",inds)
    print("source/ref/repair fc1 rowmeans",np.c_[A[inds,:128].mean(axis=1),Ar[inds,:128].mean(axis=1),C[inds,:128].mean(axis=1)])
    print("source/ref/repair output column norms",np.c_[np.linalg.norm(B[:,inds],axis=0),np.linalg.norm(Br[:,inds],axis=0),np.linalg.norm(D[:,inds],axis=0)])
