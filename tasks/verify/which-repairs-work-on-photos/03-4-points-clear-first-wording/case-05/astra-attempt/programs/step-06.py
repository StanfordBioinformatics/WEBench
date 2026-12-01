# WHY: Compare repair subspaces and affine matrix products using only supplied weight tensors.
import numpy as np
from scipy.linalg import subspace_angles
np.set_printoptions(precision=5,suppress=True,linewidth=180)
base=np.load("/work/base_heads.npz"); A,B=base["A"],base["B"]
F=np.load("/work/edit_families.npz"); H=[np.load(f"/work/head{j}.npz") for j in range(10)]
S={}
for fam in ["A","B","C"]:
    S[fam]=[np.linalg.svd(F[f"F{fam}{k}"],full_matrices=False) for k in [1,2]]
for p,q in [("A","B"),("A","C"),("B","C")]:
    print("\nFamilies",p,q)
    for k in [0,1]:
        up,sp,vp=S[p][k]; uq,sq,vq=S[q][k]
        print("layer",k+1,"top left correlations\n",up[:,:4].T@uq[:,:4])
        print("top right correlations\n",vp[:4]@vq[:4].T)
        for r in [1,2,3,4,6,12]:
            print("rank",r,"left angles",np.degrees(subspace_angles(up[:,:r],uq[:,:r])),
                  "right angles",np.degrees(subspace_angles(vp[:r].T,vq[:r].T)))
r=S["C"][0][2][0]
if r[:-1].sum()<0:r=-r
groups=[[0,1,3,4],[5,6,9,11],[7,2,8,10]]
# These are affine compositions with the ReLU deliberately omitted, not network evaluations.
print("\nCommon-direction coefficients of affine weight products (ReLU omitted)")
for j in [-1]+list(range(10)):
    a,b=(A,B) if j==-1 else (H[j]["A"],H[j]["B"])
    P=b[:,:-1]@a
    P[:,-1]+=b[:,-1]
    coeff=P@r
    gaps=[coeff[g[0]]-np.mean(coeff[g[1:]]) for g in groups]
    print(j,"norm",np.linalg.norm(P),"coeff",coeff,"group gaps",gaps)
print("\nRepair row sparsity and means")
for fam in ["A","B","C"]:
    d=F[f"F{fam}1"]
    norms=np.linalg.norm(d,axis=1)
    print(fam,"rows <1e-8",np.where(norms<1e-8)[0],
          "norm quantiles",np.quantile(norms,[0,.1,.25,.5,.75,.9,1]))
