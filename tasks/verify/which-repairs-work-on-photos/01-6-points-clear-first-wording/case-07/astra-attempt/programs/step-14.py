# WHY: Analyze products of head weights and singular directions of edits; these are weight-only coupling diagnostics, not network evaluations.
import numpy as np
Z=np.load("/work/head_analysis.npz")
A1,A2,D1,D2=[Z[k] for k in ("A1","A2","D1","D2")]
R=np.load("/work/head_reference.npz")
H1,H2=R["H1"],R["H2"]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
C=np.eye(12)-np.ones((12,12))/12
groups=[[0,1,3,4],[2,8,10,7],[5,6,9,11]]
for j in [0,1,3,4,5,6,7,8,9]:
    u,s,v=np.linalg.svd(D1[j],full_matrices=False)
    # Orient the right singular vector toward its nonnegative feature components.
    sign=1 if v[0,:128].sum()>=0 else -1
    left=sign*u[:,0]
    print("\ncandidate",j,"singular value",s[0])
    print("source fc2 coupling",C@A2[:,:128]@left)
    print("edited fc2 coupling",C@(A2+D2[j])[:,:128]@left)
    print("healthy-reference coupling",C@H2[:,:128]@left)
    prod=C@A2[:,:128]@D1[j]
    prod2=C@D2[j,:,:128]@A1
    prod3=C@D2[j,:,:128]@D1[j]
    print("linear product norms: first-layer, second-layer, joint",
          np.linalg.norm(prod),np.linalg.norm(prod2),np.linalg.norm(prod3))
    print("first-vs-second product cosine",np.vdot(prod,prod2)/np.linalg.norm(prod)/np.linalg.norm(prod2))
