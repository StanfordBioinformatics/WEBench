# WHY: Measure projections of weight rows onto weight-derived singular directions; no input or activation evaluation.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
base=np.load("/work/base_heads.npz"); A,B=base["A"],base["B"]
F=np.load("/work/edit_families.npz")
H=[np.load(f"/work/head{j}.npz") for j in range(10)]
groups=[[0,1,3,4],[5,6,9,11],[7,2,8,10]]
for family in ["A","B","C"]:
    d1,d2=F[f"F{family}1"],F[f"F{family}2"]
    u1,s1,v1=np.linalg.svd(d1,full_matrices=False)
    u2,s2,v2=np.linalg.svd(d2,full_matrices=False)
    print("\nfamily",family)
    for k in range(3):
        r=v2[k].copy()
        if r[:-1].sum()<0: r=-r
        print("D2 direction",k,"bias",r[-1],"mean/std",r[:-1].mean(),r[:-1].std(),
              "negative",np.sum(r[:-1]<0))
        print("source row projections",B@r)
        print("reference row projections",(B+d2)@r)
    print("D1 left direction alignment with source output rows:\n", B[:,:-1]@u1[:,:3])
r=np.linalg.svd(F["FC2"],full_matrices=False)[2][0]
if r[:-1].sum()<0:r=-r
print("\nCandidate output-row projections on C dominant direction")
for j in [-1]+list(range(10)):
    b=B if j==-1 else H[j]["B"]
    p=b@r
    gaps=[p[g[0]]-np.mean(p[g[1:]]) for g in groups]
    # Contrast row norms after removal of the common edit direction.
    pairs=[b[g[0]]-b[k] for g in groups for k in g[1:]]
    pairs=np.array(pairs)
    transverse=pairs-np.outer(pairs@r,r)
    print(j,"proj",p,"merged-minus-other",gaps,"transverse norms",np.linalg.norm(transverse,axis=1))
print("\nD1 shared projection coefficients and correlation")
r1=np.linalg.svd(F["FC1"],full_matrices=False)[2][0]
if r1[:-1].sum()<0:r1=-r1
Q=np.stack([A@r1]+[h["A"]@r1 for h in H])
print("projection norms",np.linalg.norm(Q,axis=1))
print("pairwise cosines\n",Q@Q.T/np.outer(np.linalg.norm(Q,axis=1),np.linalg.norm(Q,axis=1)))
