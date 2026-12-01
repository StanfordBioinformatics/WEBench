# WHY: Recover scalar relationships among weight edits and compare group-specific repair strengths, using no network behavior.
import numpy as np
H=np.load("/work/heads.npz"); A=H["A"];B=H["B"]
np.set_printoptions(precision=6,suppress=True,linewidth=180)
for i,j in [(0,5),(1,2),(9,3),(0,6)]:
    print("\npair",i,j)
    X,Y=H[f"B{i}"],H[f"B{j}"]
    for r in range(12):
        x=X[r]-B[r];y=Y[r]-B[r]
        t=x@y/(x@x)
        print(r,"delta scale",t,"residual",np.linalg.norm(y-t*x))
    C=np.column_stack([B.ravel(),X.ravel(),np.ones(B.size)])
    t=np.linalg.lstsq(C,Y.ravel(),rcond=None)[0]
    print("global source/base/constant coefficients",t,"residual",np.linalg.norm(Y.ravel()-C@t))
for name in ["A","B"]:
    X=H[f"{name}0"];Y=H[f"{name}6"];S=H[name]
    t=np.sum(X*Y)/np.sum(X*X)
    print(name,"6~scale0",t,"residual",np.linalg.norm(Y-t*X),
          "residual singulars",np.linalg.svd(Y-t*X,compute_uv=False)[:15])
for j in [7,8]:
    D1=H[f"A{j}"]-A
    P=np.outer(A[:,:128].mean(axis=1),np.r_[np.ones(128),0])
    alpha=-np.sum(D1*P)/np.sum(P*P)
    print("fc1 column-mean removal",j,"strength",alpha,"residual",np.linalg.norm(D1+alpha*P))
    print("B edit",j,"row sums",np.sum((H[f"B{j}"]-B)[:,:128],axis=1),
          "bias edits",(H[f"B{j}"]-B)[:,-1])
print("B source row sums",B[:,:128].sum(axis=1))
for j in range(10):
    print("B",j,"row sums",H[f"B{j}"][:,:128].sum(axis=1))
