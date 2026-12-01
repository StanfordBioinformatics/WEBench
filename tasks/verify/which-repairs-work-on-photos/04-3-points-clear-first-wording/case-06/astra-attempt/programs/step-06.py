# WHY: Decompose centering edits and compare parameter-space repair directions; no inputs or activations are used.
import numpy as np
z=np.load("/work/heads.npz"); A=z["A"]; B=z["B"]; D1=z["D1"]; D2=z["D2"]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
for j in [0,2,3,5,8,9]:
    e=D2[j]
    u,s,v=np.linalg.svd(e,full_matrices=False)
    print("\ncandidate",j,"D2 weight singulars",np.linalg.svd(e[:,:128],compute_uv=False))
    print("D2 left singular vectors (top 3)\n",u[:,:3])
    print("D2 right bias entries, mean, std",np.column_stack([v[:3,-1],v[:3,:128].mean(1),v[:3,:128].std(1)]))
    print("D2 right uniform-direction cos",v[:3,:128].sum(1)/np.sqrt(128))
# Parameter-space comparison to an extrapolated common direction from the unspiked pair 7/8.
for alpha in [.61,.8,1.0]:
    ref1=A+D1[8]/alpha; ref2=B+D2[8]/alpha
    print("\nreference candidate8 extrapolation alpha",alpha,
          "norms",np.linalg.norm(ref1),np.linalg.norm(ref2))
    print("source distances",np.linalg.norm(A-ref1),np.linalg.norm(B-ref2))
    for j in range(10):
        print(j,"distances",np.round([np.linalg.norm(A+D1[j]-ref1),np.linalg.norm(B+D2[j]-ref2)],5))
# Test whether family 5 is a low-rank transformation of the family 8 corrections.
for j in [0,2,3,4,5,9]:
    U,s,V=np.linalg.svd(D1[8],full_matrices=False); U=U[:,:12]; V=V[:12]
    print("D1",j,"outside cand8 left/right subspaces",
          np.linalg.norm(D1[j]-U@(U.T@D1[j])),
          np.linalg.norm(D1[j]-(D1[j]@V.T)@V))
