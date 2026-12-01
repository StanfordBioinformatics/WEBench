# WHY: Test algebraic hidden-unit scaling relationships between candidate and reference weight tensors.
import numpy as np
from scipy.optimize import linear_sum_assignment
Z=np.load("/work/heads.npz"); R=np.load("/work/reference.npz")
A1,A2=Z["A1"],Z["A2"]; H1,H2=R["H1"],R["H2"]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
def center(X):return X-X.mean(0,keepdims=True)
T=center(H2[:,:-1]); S=center(A2[:,:-1])
for j in range(10):
    B1=A1+Z[f"D1_{j}"]; B2=A2+Z[f"D2_{j}"]
    B=center(B2[:,:-1])
    scales=np.sum(B*T,axis=0)/np.sum(T*T,axis=0)
    resid=B-T*scales
    print("cand",j,"column-scale residual",np.linalg.norm(resid),"relative",np.linalg.norm(resid)/np.linalg.norm(B),
          "scales min/median/max",scales.min(),np.median(scales),scales.max())
    # Simultaneous common source contribution plus individually scaled reference columns.
    Sp=S-T*(np.sum(S*T,axis=0)/np.sum(T*T,axis=0))
    c=np.sum(Sp*B)/np.sum(Sp*Sp)
    scales2=np.sum((B-c*S)*T,axis=0)/np.sum(T*T,axis=0)
    resid2=B-c*S-T*scales2
    print("  source + column-scaled reference",c,"resid",np.linalg.norm(resid2))
    # Weight-coordinate agreement after the inferred gauge transformation.
    pos=np.maximum(scales,1e-4)
    err=np.linalg.norm(B1*pos[:,None]-H1)
    print("  reciprocal input-row scale error",err)
    if j in (0,5,8,9):
        corr=T.T@B / np.linalg.norm(T,axis=0)[:,None] / np.linalg.norm(B,axis=0)[None,:]
        rr,cc=linear_sum_assignment(-corr)
        print("  assigned positive column cosine mean",np.mean(corr[rr,cc]),"unchanged units",np.sum(rr==cc))
        if j==8:
            print("scales",scales)
            print("residual norms",np.linalg.norm(resid,axis=0))
