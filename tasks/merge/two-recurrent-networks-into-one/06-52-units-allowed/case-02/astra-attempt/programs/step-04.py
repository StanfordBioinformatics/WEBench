# WHY: Compute a joint controllability decomposition using only algebraic products of source-derived matrices.
import numpy as np
import scipy.linalg as la
S=np.load("/work/linear_structure.npz")
M=la.block_diag(S["A_M"],S["B_M"])
G=np.vstack([S["A_G"],S["B_G"]])
b=np.r_[S["A_b"],S["B_b"]]
K=np.column_stack([G,b])
blocks=[]
for k in range(256):
    blocks.append(K)
    K=M@K
U,s,vt=la.svd(np.concatenate(blocks,axis=1),full_matrices=False)
np.set_printoptions(precision=10,suppress=False,linewidth=160)
print("Joint controllability singular values:",s)
for d in [16,18,20,22,24,32]:
    P=U[:,:d]; Mr=P.T@M@P
    print("dimension",d,"forcing residual",la.norm(np.column_stack([G,b])-P@(P.T@np.column_stack([G,b]))),
          "invariance residual",la.norm(M@P-P@Mr),"spectral radius",max(abs(la.eigvals(Mr))))
# A norm bound for the linear approximation, not a trajectory for any input.
P=U[:,:16]; Mr=P.T@M@P; Gr=P.T@G; br=P.T@b
print("reduced M",Mr)
print("reduced G",Gr)
print("reduced b",br)
print("operator norms",la.norm(Mr,2),la.norm(Gr,2))
np.savez("/work/joint_structure.npz",M=M,G=G,b=b,U=U,s=s)
