# WHY: Recover weight-only projection/scaling formulas and compare candidates to their shared update directions.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
z=np.load("/work/head_analysis.npz")
A,B,D1,D2=[z[k] for k in ("A","B","D1","D2")]
unit=np.ones(128)/np.sqrt(128)
base=np.column_stack((-np.outer(A[:,:128]@unit,unit),np.zeros(128)))
for j in [2,9]:
    t=np.vdot(D1[j],base)/np.vdot(base,base)
    print("candidate",j,"fc1 mean-removal coefficient",t,"residual",np.linalg.norm(D1[j]-t*base))
    C=D2[j]
    R=np.column_stack((np.full(128,1/np.sqrt(128)),np.zeros(128)))
    # Decompose output changes into hidden-uniform, bias, and remaining components.
    mean=C[:,:128].mean(axis=1)
    print("d2 row mean:",mean)
    print("d2 bias:",C[:,-1])
    print("d2 residual after hidden-uniform and bias:",np.linalg.norm(C[:,:128]-mean[:,None]))
print("source B weight row means:",B[:,:128].mean(axis=1))
groups=[[0,1,3,10],[2,4,7,9],[6,5,8,11]]
for j in [-1,0,1,2,3,4,5,6,7,8,9]:
    C=B if j==-1 else B+D2[j]
    print("\nCAND",j,"B row weight sums:",C[:,:128].sum(axis=1))
    print("group-centroid norms:",[np.linalg.norm(C[g].mean(axis=0)) for g in groups])
    print("within-group contrast norms:",[np.linalg.norm(C[g]-C[g].mean(axis=0)) for g in groups])
# Candidate 4's large class-0 bias is isolated to reconstruct the common base for comparison.
Cbase=B+D2[4]
for a,b in [(0,10),(4,9)]:
    source_diff=Cbase[a]-Cbase[b]
    if a==0:
        source_diff=source_diff.copy()
        source_diff[-1]-=3.0
    target_diff=(B+D2[6])[a]-(B+D2[6])[b]
    scale=np.vdot(source_diff,target_diff)/np.vdot(source_diff,source_diff)
    print("candidate6 pair",a,b,"contrast scale",scale,"residual",np.linalg.norm(target_diff-scale*source_diff))
print("7 minus (80/61)*8 d2:\n",D2[7]-(80/61)*D2[8])
