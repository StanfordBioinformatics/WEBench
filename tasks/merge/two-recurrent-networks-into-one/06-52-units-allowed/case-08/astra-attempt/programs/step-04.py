# WHY: Compute joint weight-derived reachability and input-domain bounds, without running any network.
import numpy as np
from scipy.linalg import block_diag
d=np.load("/work/linear_parts.npz")
F=block_diag(d["A_F"],d["B_F"])
G=np.vstack((d["A_G"],d["B_G"]))
b=np.concatenate((d["A_b"],d["B_b"]))
D=np.column_stack((G,b))
terms=[]; P=D.copy()
abs_sum=np.zeros_like(D)
for k in range(1500):
    if k<256: terms.append(P.copy())
    abs_sum+=np.abs(P)
    P=F@P
R=np.concatenate(terms,axis=1)
U,s,vt=np.linalg.svd(R,full_matrices=False)
np.set_printoptions(precision=10,suppress=False,linewidth=150)
print("joint reachability singular values",s)
for rank in (15,16,18,20,22,24,30):
    Q=U[:,:rank]
    print("rank",rank,
          "relative D residual",np.linalg.norm(D-Q@(Q.T@D))/np.linalg.norm(D),
          "invariance residual",np.linalg.norm(F@Q-Q@(Q.T@F@Q)),
          "spectral radius",max(abs(np.linalg.eigvals(Q.T@F@Q))))
print("linear all-domain bound per subsystem",
      abs_sum[:48].sum(axis=1).min(),abs_sum[:48].sum(axis=1).max(),
      abs_sum[48:].sum(axis=1).min(),abs_sum[48:].sum(axis=1).max())
print("bias-only absolute bounds",abs_sum[:,-1].min(),abs_sum[:,-1].max())
# Reachable subspace pole lists from each weight-derived realization.
for p in ("A","B"):
    f=d[p+"_F"]; dd=np.column_stack((d[p+"_G"],d[p+"_b"]))
    rr=np.concatenate([np.linalg.matrix_power(f,k)@dd for k in range(100)],axis=1)
    uu,ss,_=np.linalg.svd(rr,full_matrices=False)
    print(p,"reachability tail",ss[13:20])
    print(p,"reachable poles",np.linalg.eigvals(uu[:,:15].T@f@uu[:,:15]))
np.savez("/work/joint_linear.npz",F=F,G=G,b=b,U=U,s=s,domain_bound=abs_sum)
