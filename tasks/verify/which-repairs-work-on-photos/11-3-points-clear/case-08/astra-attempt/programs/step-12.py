# WHY: Check whether simple scalar transformations recover float32 weight tensors, indicating a direct stored-weight restoration.
import numpy as np
Z=np.load("/work/weight_comparisons.npz")
B=Z["B"][:,:128]
R=np.load("/work/structural_reference.npz")
H=R["H2"][:,:128]
D=R["R2"][:,:128]
for name,X in [("reference",H),("update",D)]:
    best=[]
    for a in np.arange(.2,3.00001,.00125):
        Y=X/a
        r=np.linalg.norm(Y-Y.astype(np.float32).astype(np.float64))/np.linalg.norm(Y)
        best.append((r,a))
    print(name,"best relative float32 residues",sorted(best)[:8])
# Summary of output-bias intervention magnitudes and class-coefficient norms.
for j in range(10):
    C=Z["B"]+Z["D2"][j]
    print(j,"bias min/max",C[:,-1].min(),C[:,-1].max(),
          "weight/bias update norms",np.linalg.norm(Z["D2"][j,:,:128]),np.linalg.norm(Z["D2"][j,:,-1]))
# Per-class composed coefficient norms in the reference, without any inputs.
Q=R["H2"][:,:128]@R["H1"][:,:128]
Q-=Q.mean(0)
print("reference per-class coefficient norms",np.linalg.norm(Q,axis=1))
