# WHY: Decompose edit tensors against weight-derived directions; no inputs or activations are used.
import numpy as np
Z=np.load("/work/weights.npz")
A=Z["fc2_w"]; B=Z["fc1_w"]; b=Z["fc1_b"]
C=[8,17,3,9,19,0,13,11,12,15]
for j,c in enumerate(C):
    D=Z[f"edit{j}_dw"]
    print("\nEDIT",j,"target",c)
    for r in np.flatnonzero(np.linalg.norm(D,axis=1)>1e-10):
        d=D[r]; small=np.argsort(np.abs(d))[:85]
        # Weight-only least squares on small edit coordinates.
        X=np.c_[np.ones(128),A[c],A.mean(0),b,B.mean(1)]
        coef=np.linalg.lstsq(X[small],d[small],rcond=None)[0]
        res=d-X@coef
        print("row",r,"coefficients [1,A_c,meanA,b,meanB]",np.round(coef,6),
              "relative small residual",np.linalg.norm(res[small])/np.linalg.norm(d[small]))
        print("d quantiles",np.round(np.quantile(d,[0,.1,.25,.5,.75,.9,1]),5))
        print("corr to [A_c,meanA,b,meanB,normB,normAcol]",
              np.round([np.corrcoef(d,v)[0,1] for v in
                        [A[c],A.mean(0),b,B.mean(1),np.linalg.norm(B,axis=1),np.linalg.norm(A,axis=0)]],4))
    d=D[c]
    order=np.argsort(A[c])
    print("10 most positive target weight coords (k,A_c,d):",
          [(int(k),round(A[c,k],4),round(d[k],6)) for k in order[-10:]])
    if j in [0,1,8,9]:
        print("all target coefficients",np.round(d,6))
print("\nhead row-sum ranges", B.sum(1).min(),B.sum(1).max())
print("smallest fc1 row sums",[(int(k),round(B[k].sum(),4)) for k in np.argsort(B.sum(1))[:24]])
