# WHY: Inspect column support and algebraic coupling of edits, and save the checkpoint-derived reference.
import numpy as np
Z=np.load("/work/heads.npz")
A1,A2=Z["A1"],Z["A2"]
H1=A1+Z["D1_2"]
H2=A2+Z["D2_6"]/.875
np.savez("/work/reference.npz", H1=H1,H2=H2)
np.set_printoptions(precision=5,suppress=True,linewidth=180)
dead=[16,34,39,60,61,90,96,107]
print("FC2 edits on the eight unsupported FC1 units")
for j in range(10):
    D=Z[f"D2_{j}"]
    print(j,np.linalg.norm(D[:,dead],axis=0))
print("\nCoupling to leading FC1 edit direction")
u=np.linalg.svd(Z["D1_0"],full_matrices=False)[0][:,0]
for j in range(10):
    B2=A2+Z[f"D2_{j}"]
    print(j,"B2*u0 norm",np.linalg.norm(B2[:,:-1]@u),
          "D2*u0 norm",np.linalg.norm(Z[f"D2_{j}"][:,:-1]@u))
print("source coupling",np.linalg.norm(A2[:,:-1]@u))
for j in (0,4,5,7,8):
    D1=Z[f"D1_{j}"]; D2=Z[f"D2_{j}"]
    print("\nCAND",j)
    print("FC2 delta column norms:",np.linalg.norm(D2[:,:-1],axis=0))
    print("FC2 column-sum delta",np.linalg.norm(D2.sum(0)), "reference",np.linalg.norm((H2-A2).sum(0)))
    # Relationships between weight matrices only, including per-row FC2 scaling.
    coef=np.sum(D2[:,:-1]*(H2-A2)[:,:-1],axis=1)/np.sum((H2-A2)[:,:-1]**2,axis=1)
    print("per-class coefficient along checkpoint delta",coef)
print("\nReference/source output weight row means")
print(A2[:,:-1].mean(1))
print(H2[:,:-1].mean(1))
print("Reference bias",H2[:,-1])
