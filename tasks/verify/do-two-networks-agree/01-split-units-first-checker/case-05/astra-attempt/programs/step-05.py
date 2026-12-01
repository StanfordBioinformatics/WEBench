# WHY: Identify sparse affine features and second-layer gate structure from symbolic expressions.
import numpy as np
S = np.load("/work/algebra.npz")
C = np.load("/work/answer.npz")
G1,G2 = S["groups1"],S["groups2"]
nnz = np.count_nonzero(G1[:,:16],axis=1)
print("first-layer input-nonzero counts:",np.unique(nnz,return_counts=True))
for k in np.flatnonzero(nnz<=4):
    print("sparse G1",int(k),"input coeffs",
          [(int(j),float(G1[k,j])) for j in np.flatnonzero(G1[k,:16])],
          "constant",float(G1[k,-1]))
ka = np.unique(C["a_group"][1].astype(int))
kb = np.unique(C["b_group"][1].astype(int))
onlya = np.setdiff1d(ka,kb)
print("UNMATCHED SECOND-LAYER GROUPS")
for k in onlya:
    p = G2[k]
    coeff=p[16:528]
    nz=np.flatnonzero(coeff)
    lo=p[-1]+np.minimum(coeff,0)@S["upper"][16:528]
    hi=p[-1]+np.maximum(coeff,0)@S["upper"][16:528]
    print("G2",int(k),"c",p[-1],"positive",int(np.sum(coeff>0)),
          "negative",int(np.sum(coeff<0)),"bounds",float(lo),float(hi),
          "largest",[(int(j),float(coeff[j])) for j in np.argsort(-np.abs(coeff))[:7]])
print("SPARSE SECOND-LAYER GROUPS")
for k,p in enumerate(G2):
    nz=np.flatnonzero(p[16:528])
    if len(nz)<=40:
        print("G2",k,"c",p[-1],"terms",[(int(j),float(p[16+j])) for j in nz])
