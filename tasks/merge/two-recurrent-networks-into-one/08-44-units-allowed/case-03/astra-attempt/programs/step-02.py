# WHY: Identify weight-defined unit classes, dependency structure, and potential signed duplicate dynamics.
import numpy as np
from scipy.spatial.distance import cdist
D=np.load("/work/sources.npz")
np.set_printoptions(precision=4,suppress=True,linewidth=180)
for p in ["A","B"]:
    I=D[p+"_W_ih"].reshape(3,64,8)
    R=D[p+"_W_hh"].reshape(3,64,64)
    bi=D[p+"_b_ih"].reshape(3,64); bh=D[p+"_b_hh"].reshape(3,64)
    V=D[p+"_V"]
    print("\n",p,"unit: input norms r,z,n | rec norms r,z,n | bi | bh | V norm")
    for u in range(64):
        print(u,np.linalg.norm(I[:,u],axis=1),np.linalg.norm(R[:,u],axis=1),bi[:,u],bh[:,u],round(np.linalg.norm(V[:,u]),4))
    print("nonzero rows input:", [np.where(np.any(I[g]!=0,axis=1))[0].tolist() for g in range(3)])
    print("nonzero row counts recurrent:",[np.count_nonzero(R[g],axis=1).tolist() for g in range(3)])
