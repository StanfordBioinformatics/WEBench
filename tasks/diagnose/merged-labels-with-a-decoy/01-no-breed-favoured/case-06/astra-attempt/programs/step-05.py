# WHY: Project fc2 rows away from dominant fc1 weight directions to estimate broad row offsets.
import numpy as np
d=np.load("/work/head.npz")
A,b,V,c=(d[k] for k in ("A","b","V","c"))
u,s,vt=np.linalg.svd(A,full_matrices=False)
np.set_printoptions(precision=5,suppress=True,linewidth=180)
one=np.ones(128)
for k in [0,2,4,6,8,10,12,16,20,24,32,48]:
    U=u[:,:k]
    r=one-U@(U.T@one)
    offsets=(V@r)/(r@r)
    residual=V-(V@U)@U.T-offsets[:,None]*r[None,:]
    se=np.linalg.norm(residual,axis=1)/np.sqrt((127-k)*(r@r))
    print("k",k,"remaining constant norm",np.linalg.norm(r))
    print("offset:",offsets)
    print("SE:",se)
print("Centering fc1 over its input dimension before SVD:")
Ac=A-A.mean(axis=1,keepdims=True)
uc,sc,_=np.linalg.svd(Ac,full_matrices=False)
for k in [4,8,10,12,16,24]:
    U=uc[:,:k]
    r=one-U@(U.T@one)
    offsets=V@r/(r@r)
    print("k",k,"offset:",offsets)
