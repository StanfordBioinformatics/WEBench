# WHY: Encode the stated constant/shared-row fault correction as low-rank edits.
import numpy as np
z=np.load("/work/weights.npz")
A=z["fc1_w"]; a=z["fc1_b"]
B=z["fc2_w"]; b=z["fc2_b"]
M=z["mislabel_matrix"]
S=np.flatnonzero(M.sum(axis=1)>0)
T=np.flatnonzero(M.sum(axis=0)>0)

m=A.mean(axis=1)
q=B[S].mean(axis=0)
t=B[T].mean(axis=1)

U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((129,12),dtype=np.float64)
U2=np.zeros((12,12),dtype=np.float64)
V2=np.zeros((129,12),dtype=np.float64)

# One rank-one correction removes each fc1 row's estimated added constant.
U1[:,0]=-m
V1[:,0]=1.0

# Shared correction for the nine merged-away classes.
U2[S,0]=-1.0
V2[:128,0]=q
V2[128,0]=q.mean()

# Only constant corrections for the three recipient classes.
U2[T,1]=-t
V2[:,1]=1.0

np.savez("/work/answer.npz",U1=U1,V1=V1,U2=U2,V2=V2)

D1=U1@V1.T; D2=U2@V2.T
Anew=np.column_stack([A,a])+D1
Bnew=np.column_stack([B,b])+D2
print("Submitted shapes/dtypes:",
      [(k,v.shape,str(v.dtype)) for k,v in dict(U1=U1,V1=V1,U2=U2,V2=V2).items()])
print("Number of submitted entries:",sum(v.size for v in [U1,V1,U2,V2]))
print("Edit ranks:",np.linalg.matrix_rank(D1),np.linalg.matrix_rank(D2))
print("Finite:",all(np.isfinite(v).all() for v in [U1,V1,U2,V2]))
print("Maximum absolute repaired fc1 row mean:",abs(Anew[:,:128].mean(1)).max())
print("Repaired fc2 row means:",Bnew[:,:128].mean(1))
print("Maximum change to pairwise suppressed weight differences:",
      max(np.max(abs((Bnew[i]-Bnew[j])-
                     (np.r_[B[i],b[i]]-np.r_[B[j],b[j]])))
          for i in S for j in S))
print("No network evaluations or photograph tests were performed.")
