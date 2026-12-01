# WHY: Diagnose the saved repair in raw and composed weight geometries, without computing any network activations.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
d=np.load("/work/repair_diagnostics.npz")
A=d["A_repaired"]; B=d["B_repaired"]
groups=[([0,1,11],3),([2,6,8],10),([5,7,9],4)]
for name,Z in [("affine fc2",B),("weight product",B[:,:128]@A)]:
    print("\nMetric:",name)
    for removed,target in groups:
        idx=removed+[target]
        R=Z[removed]; m=R.mean(0)
        gm=R@R.T
        reference=(gm.sum()-np.trace(gm))/6
        obs=Z[target]@m
        centered=Z[idx]-Z[idx].mean(0)
        print("group",idx)
        print("row norms",np.linalg.norm(Z[idx],axis=1))
        print("within-group norms",np.linalg.norm(centered,axis=1))
        print("D pair covariance, T-D covariance, excess / Dmean norm squared",
              reference,obs,(obs-reference)/(m@m))
        print("within-group Gram",centered@centered.T)
print("\nOriginal versus repaired fc1 norms",np.linalg.norm(W["fc1_w"]),np.linalg.norm(A[:,:128]))
print("Repaired affine fc2 singular values",np.linalg.svd(B,compute_uv=False))
