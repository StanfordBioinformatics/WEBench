# WHY: Recover candidate 3's algebraic output-row transformation from the supplied weight matrices.
import numpy as np
np.set_printoptions(precision=6,suppress=True,linewidth=180)
Z=np.load("/work/head_edits.npz");B=Z["B"];A=Z["A"]
D=Z["D2_3"]
q=np.r_[np.ones(128),0.]
r=np.r_[np.zeros(128),1.]
for basisname,X in [("source rows",B),("source rows plus constant weights",np.vstack([B,q])),
                    ("source rows plus constant weights and biases",np.vstack([B,q,r]))]:
    T=D@np.linalg.pinv(X)
    resid=np.linalg.norm(D-T@X)/np.linalg.norm(D)
    print(basisname,"relative residual",resid)
    if resid<1e-8: print("coefficients",T)
print("\nCentered D2_3 rows within each group")
for g in [[2,3,8,10],[0,1,7,4],[5,9,11,6]]:
    C=D[:,:-1]-D[:,:-1].mean(1)[:,None]
    print(g,"non-merged pair differences",
          [np.linalg.norm(C[g[0]]-C[x]) for x in g[1:-1]],
          "merged/non-merged coefficient",C[g[-1]]@C[g[0]]/(C[g[0]]@C[g[0]]))
print("\nFit rank-one fc1 corrections to weight-derived class-contrast vectors")
c=np.full(12,-1/9);c[[4,6,10]]=1/3
groups=[[2,3,8,10],[0,1,7,4],[5,9,11,6]]
G=np.zeros((3,12))
for i,g in enumerate(groups): G[i,g[-1]]=1;G[i,g[:-1]]=-1/3
X=np.column_stack([B[:,:-1].T@G.T, A[:,:-1].mean(1), A[:,-1],np.ones(128)])
for j in [0,3,4,5,7,9]:
    y=Z[f"D1_{j}"][:,:-1].mean(1)
    coef=np.linalg.lstsq(X,y,rcond=None)[0]
    print(j,"coefficient",coef,"relative residual",np.linalg.norm(y-X@coef)/np.linalg.norm(y))
