# WHY: Remove unnecessary map amplification using a weight-derived controllable-subspace projection.
import numpy as np
import scipy.linalg as la
D=np.load("/work/sources.npz"); Q=np.load("/work/blocks.npz")
T0=np.load("/work/B_from_A.npy")
J=np.column_stack((Q["A_G"],Q["A_d"]))
powers=[J]
for k in range(1,64):
    powers.append(Q["A_F"]@powers[-1])
K=np.concatenate(powers,axis=1)
U,s,_=la.svd(K,full_matrices=False)
U=U[:,:16]
T=T0@U@U.T
print("Krylov singular values",s[:20])
print("old/new map operator norms",la.norm(T0,2),la.norm(T,2))
print("input+bias mapping residual",la.norm(T@J-np.column_stack((Q["B_G"],Q["B_d"]))))
print("driven-space intertwining residual",la.norm((T@Q["A_F"]-Q["B_F"]@T)@U))
np.save("/work/B_from_A.npy",T)
np.save("/work/A_driven_basis.npy",U)
ans=dict(np.load("/work/answer.npz"))
R=ans["W_hh"].reshape(3,80,80)
LA=Q["A_lin"]; LB=Q["B_lin"]; NB=Q["B_non"]; extra=np.arange(64,79)
RR=D["B_W_hh"].reshape(3,64,64)
for g in range(3):
    R[g][np.ix_(extra,LA)]=RR[g][np.ix_(NB,LB)]@T
ans["V"][4:,LA]=D["B_V"][:,LB]@T
np.savez("/work/answer.npz",**ans)
print("Updated the merge; largest parameter",max(np.max(abs(a)) for a in ans.values()))
