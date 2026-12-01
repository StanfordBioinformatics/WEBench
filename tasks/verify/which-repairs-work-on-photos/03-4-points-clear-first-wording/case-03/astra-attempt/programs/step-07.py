# WHY: Analyze output-weight geometry and prove any class dominance over the nonnegative hidden-state cone.
import numpy as np
from scipy.optimize import linprog
np.set_printoptions(precision=5,suppress=True,linewidth=180)
Z=np.load("/work/heads.npz"); A,B,D,E,P,Q=[Z[k] for k in ["A","B","D","E","P","Q"]]
F=np.load("/work/broad_full_output.npy")
mats=[B,F]+list(Q)
names=["source","broad"]+list(range(10))
for name,q in zip(names,mats):
    w=q[:,:128]
    top=np.bincount(np.argmax(w,axis=0),minlength=12)
    print("\n",name,"coordinate-wise largest-weight counts",top)
    print("positive-weight norm",np.linalg.norm(np.maximum(w,0),axis=1))
    print("within-row max",np.max(w,axis=1))
    dominated=[]
    # If another-row convex combination exceeds a row in every coefficient
    # (including bias), it dominates that row for every nonnegative hidden vector.
    for i in range(12):
        other=np.delete(q,i,axis=0)
        r=linprog(np.zeros(11),A_ub=-other.T,b_ub=-q[i],
                  A_eq=np.ones((1,11)),b_eq=[1.0],
                  bounds=[(0,None)]*11,method="highs")
        if r.success:
            dominated.append(i)
    print("convex-combination dominated rows",dominated)
# Recover the exact affine coefficient formula of candidate2's analytic edit.
X=np.column_stack([B[:,:128].mean(axis=1),np.isin(np.arange(12),[0,7,8]).astype(float),np.ones(12)])
coef=np.linalg.lstsq(X,E[2,:,:128].mean(axis=1),rcond=None)[0]
print("\nCandidate2 mean-shift formula coefficients",coef,"residual",np.linalg.norm(X@coef-E[2,:,:128].mean(axis=1)))
X=np.column_stack([B[:,-1],np.isin(np.arange(12),[0,7,8]).astype(float),np.ones(12)])
coef=np.linalg.lstsq(X,E[2,:,-1],rcond=None)[0]
print("Candidate2 bias-shift formula coefficients",coef,"residual",np.linalg.norm(X@coef-E[2,:,-1]))
