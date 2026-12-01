# WHY: Compare output-weight projections onto one-sided row-energy directions (row norm plus a weight-derived directional projection), without evaluating any input.
import numpy as np
Z=np.load("/work/head_analysis.npz")
A1,A2,D1,D2=[Z[k] for k in ("A1","A2","D1","D2")]
R=np.load("/work/head_reference.npz")
H1,H2=R["H1"],R["H2"]
C=np.eye(12)-np.ones((12,12))/12
np.set_printoptions(precision=4,suppress=True,linewidth=200)
v=np.linalg.svd(D1[4,:,:128],full_matrices=False)[2][0]
v=v if v.sum()>0 else -v
groups=[[0,1,3,4],[2,8,10,7],[5,6,9,11]]
for stretch in [1.,3.,10.]:
    M=np.eye(128)+(stretch-1)*np.outer(v,v)
    F=H1[:,:128]@M
    direction=np.linalg.norm(F,axis=1)+F@v
    ref_normalizer=np.linalg.norm(direction)
    ref=C@H2[:,:128]@direction/ref_normalizer
    print("\nSTRETCH",stretch,"reference",ref)
    print("reference group gaps",[ref[g[-1]]-np.mean(ref[g[:3]]) for g in groups])
    for j in [-1]+list(range(10)):
        B1=A1 if j<0 else A1+D1[j]
        B2=A2 if j<0 else A2+D2[j]
        F=B1[:,:128]@M
        direction=np.linalg.norm(F,axis=1)+F@v
        q=C@B2[:,:128]@direction/ref_normalizer
        print(j,"distance",round(np.linalg.norm(q-ref),4),
              "group gaps",np.round([q[g[-1]]-np.mean(q[g[:3]]) for g in groups],4),
              "coefficients",q)
