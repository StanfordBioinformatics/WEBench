# WHY: Inspect coefficient structure and weight-only projections, including possible low-activity directions.
import numpy as np
Z=np.load("/work/weights_copy.npz")
A,a,V=Z["fc1_w"],Z["fc1_b"],Z["fc2_w"]
cs=[1,12,19,16,3,6,7,14,5,13]
E=np.stack([Z[f"edit{j}_dw"][c] for j,c in enumerate(cs)])
np.set_printoptions(precision=5,suppress=True,linewidth=220)
print("fc2 column mean:",V.mean(axis=0))
print("fc2 column min/max ranges:", (V.min(axis=0).min(),V.min(axis=0).max()),(V.max(axis=0).min(),V.max(axis=0).max()))
print("Table: unit, fc1 row sum, fc2 column mean, edit0..9 coefficients")
for i in np.argsort(A.sum(axis=1)):
    print(i, round(A[i].sum(),3), round(V[:,i].mean(),4), E[:,i])
for j,c in enumerate(cs):
    d=E[j]
    print("EDIT",j,"abs quantiles:",np.quantile(np.abs(d),[0,.1,.25,.5,.75,.9,.95,1]))
    for threshold in [-2,-1.5,-1,-.5,0,.5]:
        m=A.sum(axis=1)>threshold
        q=V[c]-V.mean(axis=0)
        print(" sumA >",threshold,"num",m.sum(),"edit sum",d[m].sum(),
              "centered-target align", d[m]@q[m]/(np.linalg.norm(d[m])*np.linalg.norm(q[m])))
print("Other edited rows:")
for j in [6,7]:
    D=Z[f"edit{j}_dw"]
    for r in np.flatnonzero(np.any(D!=0,axis=1)):
        print(j,r,D[r])
