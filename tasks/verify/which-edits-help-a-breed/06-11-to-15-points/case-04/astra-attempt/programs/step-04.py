# WHY: Compute weight-only alignment diagnostics with feature salience estimated from head geometry.
import numpy as np
from scipy.special import expit, ndtr
A=W["fc1_w"]; b=W["fc1_b"]; F=W["fc2_w"]
cs=[1,12,19,16,3,6,7,14,5,13]
V=np.array([W[f"edit{j}_dw"][c] for j,c in enumerate(cs)])
R=A.sum(axis=1)/np.linalg.norm(A,axis=1)
np.set_printoptions(precision=4,suppress=True,linewidth=170)
print("Columns: edit0 .. edit9")
for t in [-2,-1,0,0.5,1]:
    sal=(R>t).astype(float)
    print("row-sum cutoff",t,"count",sal.sum(),"edit sums",V@sal,
          "class align",np.array([V[j]@(sal*(F[c]-F.mean(axis=0))) for j,c in enumerate(cs)]))
for k in [.5,1,2,4]:
    sal=expit(k*R)
    print("logistic salience",k,"sums",V@sal,
          "class align",np.array([V[j]@(sal*(F[c]-F.mean(axis=0))) for j,c in enumerate(cs)]))
for j,c in enumerate(cs):
    d=V[j]
    inds=np.flatnonzero(np.abs(d)>0.0045)
    print("\nEDIT",j,"non-tiny indices",inds)
    print("coeff",d[inds])
    print("normed incoming sums",R[inds])
    print("target output weights",F[c,inds])
    if j in (6,7):
        r=10 if j==6 else 11
        for t in [-2,-1,0,0.5,1]:
            sal=(R>t).astype(float)
            print("rival",r,"cutoff",t,"relative sum",(d-W[f"edit{j}_dw"][r])@sal,
                  "relative target align",((d-W[f"edit{j}_dw"][r])*sal)@(F[c]-F.mean(axis=0)))
