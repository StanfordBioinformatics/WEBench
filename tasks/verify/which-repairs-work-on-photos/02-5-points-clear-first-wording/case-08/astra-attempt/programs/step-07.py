# WHY: Analyze class-row contrasts and convex dependence directly in the output weight matrices.
import numpy as np
from scipy.optimize import linprog
z=np.load("/work/heads.npz"); r=np.load("/work/reference.npz")
A,B,D1,D2=[z[k] for k in ("A","B","D1","D2")]
R1,R2=r["R1"],r["R2"]
groups=[([0,4,9],3),([1,5,6],2),([7,10,11],8)]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
for j in [-1]+list(range(10))+[12]:
    C=B if j==-1 else R2 if j==12 else B+D2[j]
    print("\n",j,"smallest output SV",np.linalg.svd(C,compute_uv=False)[-4:])
    for others,anchor in groups:
        v=C[anchor]-C[others].mean(0)
        vref=R2[anchor]-R2[others].mean(0)
        vs=B[anchor]-B[others].mean(0)
        print(anchor,"contrast norm",np.linalg.norm(v),"cos to ref",v@vref/np.linalg.norm(v)/np.linalg.norm(vref),
              "cos to source",v@vs/np.linalg.norm(v)/np.linalg.norm(vs),
              "bias",v[-1],"row sum",v[:-1].sum())
    dominated=[]
    for k in range(12):
        others=np.delete(np.arange(12),k)
        # A convex combination dominating this row on all nonnegative hidden vectors
        # proves that the row cannot be the unique maximum of the output affine forms.
        res=linprog(np.zeros(11),A_ub=-C[others].T,b_ub=-C[k],
                    A_eq=np.ones((1,11)),b_eq=[1.],bounds=(0,None),method="highs")
        if res.success:
            dominated.append((k,[(int(others[i]),float(res.x[i])) for i in range(11) if res.x[i]>1e-7]))
    print("convexly dominated rows",dominated)
C=B+D2[1]
Pc=B-B.mean(0)
E=C-Pc
print("\nCandidate1 post-centering edit SV",np.linalg.svd(E,compute_uv=False))
print("Candidate1 post-centering edit row sums",E[:,:128].sum(1))
print("Source and reference row means",B.mean(0)[:12],R2.mean(0)[:12])
