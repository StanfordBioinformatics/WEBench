# WHY: Measure output-weight tails and weight-only cross-layer alignments as independent structural diagnostics.
import numpy as np
D=np.load("/work/source_weights.npz")
A=D["fc2_w"]; F=D["fc1_w"]; m=F.mean(1)
print("unit: mean fc1 row mean at top 8 fc2 coordinates; fc2 q90/max for m>0; q90 for m<=0")
for j in range(12):
    ix=np.argsort(A[j])[-8:]
    print(j,round(m[ix].mean(),5),
          np.round([np.quantile(A[j,m>0],.9),A[j,m>0].max(),
                    np.quantile(A[j,m<=0],.9)],5))
C=D["conv6_w"].reshape(128,-1)
cn=np.linalg.norm(C,axis=1)
C=C/cn[:,None]
U,s,_=np.linalg.svd(C,full_matrices=False)
print("Normalized conv6 leading singular values:",np.round(s[:30],4))
# Residual directions are projections of the uniform parameter-space direction,
# not inputs or feature vectors produced by the network.
for k in [0,4,8,12,16,24,32,48,64]:
    q=np.ones(128)
    q=q-U[:,:k]@(U[:,:k].T@q)
    z=F@q
    cc=np.corrcoef(np.vstack([A,z]))[:12,12]
    print("conv6 rank removed",k,"direction norm",round(np.linalg.norm(q),3),
          "fc2 correlations",np.round(cc,4))
