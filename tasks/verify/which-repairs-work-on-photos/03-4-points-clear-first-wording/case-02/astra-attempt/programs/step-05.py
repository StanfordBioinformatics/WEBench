# WHY: Compare head weights through positive-scaling-invariant path coefficients and weight-derived directions.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=170)
H=np.load("/work/heads.npz")
A1,A2=H["A1"],H["A2"]
D18,D28=H["B1_8"]-A1,H["B2_8"]-A2
R1,R2=A1+1.25*D18,A2+1.25*D28
np.savez("/work/reference.npz", R1=R1,R2=R2)
def center(B): return B-B.mean(axis=0,keepdims=True)
def paths(B1,B2):
    return center(B2)[:,:128,None]*B1[None,:,:]
def canon(B1,B2):
    n=np.linalg.norm(B1,axis=1)
    return B1/n[:,None],center(B2)[:,:128]*n[None,:],center(B2)[:,-1]
Pr=paths(R1,R2); Cr=canon(R1,R2)
# Two weighting matrices, both derived solely from head-edit weights.
_,s,v=np.linalg.svd(D18,full_matrices=False)
T0=np.eye(129)
T1=v[:12].T*s[:12]
for name,B1,B2 in [("src",A1,A2)]+[(str(j),H[f"B1_{j}"],H[f"B2_{j}"]) for j in range(10)]:
    P=paths(B1,B2); C=canon(B1,B2)
    M=center(B2)[:,:128]@B1
    Mr=center(R2)[:,:128]@R1
    print(name,"path relerr",np.linalg.norm(P-Pr)/np.linalg.norm(Pr),
          "product relerr",np.linalg.norm(M-Mr)/np.linalg.norm(Mr),
          "canon errs",np.linalg.norm(C[0]-Cr[0]),np.linalg.norm(C[1]-Cr[1]),np.linalg.norm(C[2]-Cr[2]),
          "D1 ref error weighted",np.linalg.norm((B1-R1)@T1)/np.linalg.norm(R1@T1),
          "path ref weighted",np.linalg.norm((P-Pr)@T1)/np.linalg.norm(Pr@T1))
    print(" per-class path relerr",np.linalg.norm(P-Pr,axis=(1,2))/np.linalg.norm(Pr,axis=(1,2)))
# Exact damage decomposition for candidates 3 and 7.
print("3 minus 1 fc2 nonbias",np.max(np.abs(H["B2_3"][:,:128]-H["B2_1"][:,:128])),
      "bias delta",H["B2_3"][:,-1]-H["B2_1"][:,-1])
print("7 minus reference fc2 nonbias",np.max(np.abs(H["B2_7"][:,:128]-R2[:,:128])),
      "bias delta",H["B2_7"][:,-1]-R2[:,-1])
# How strongly each edit uses the reference repair's right subspace.
for j in range(10):
    E=H[f"B1_{j}"]-A1
    print(j,"reference right-subspace fraction",np.linalg.norm(E@v[:12].T)/np.linalg.norm(E),
          "fc2 row-sum edit norm",np.linalg.norm((H[f"B2_{j}"]-A2).sum(axis=0)))
