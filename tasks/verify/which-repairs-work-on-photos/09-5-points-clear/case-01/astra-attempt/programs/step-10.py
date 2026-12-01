# WHY: Compare second-layer columns and their algebraic coupling to first-layer edit directions.
import numpy as np
Z=np.load("/work/heads.npz"); A,B=Z["A"],Z["B"]
R=1.25*Z["D2_5"]; T=B+R
np.set_printoptions(precision=4,suppress=True,linewidth=180)
idx=np.argsort(-np.linalg.norm(R[:,:128],axis=0))[:16]
print("Largest reference correction columns",idx)
for k in idx:
    print("COLUMN",k,"source norm",np.linalg.norm(B[:,k]),"reference norm",np.linalg.norm(T[:,k]),
          "correction norm",np.linalg.norm(R[:,k]))
    print("source",B[:,k])
    print("reference",T[:,k])
    for j in [0,1,3,4,8,9]:
        print(j,(B+Z[f"D2_{j}"])[:,k])
print("First-layer correction left-vector couplings")
for j in [0,1,3,8,9]:
    U,S,V=np.linalg.svd(Z[f"D1_{j}"],full_matrices=False)
    u=U[:,0]
    if V[0,:128].sum()<0: u=-u
    H2=B+Z[f"D2_{j}"]
    print(j,"B*u",B[:,:128]@u,"D2*u",Z[f"D2_{j}"][:,:128]@u,
          "repaired B*u",H2[:,:128]@u)
