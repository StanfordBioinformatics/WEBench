# WHY: Inspect head-coordinate structure and use LP bounds over nonnegative head
# activations in source decision regions; this is bounding analysis, not inference.
import numpy as np
from scipy.optimize import linprog
A=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"])
B=np.asarray(W["fc2_w"]); cb=np.asarray(W["fc2_b"])
targets=[8,17,3,15,19,14,18,1,16,2]
D=np.array([W[f"edit{j}_dw"][c] for j,c in enumerate(targets)])
print("coord fc1_sum fc1_bias fc2_min fc2_max edit0..9")
for k in np.argsort(B.max(axis=0)):
    print(k, *["%.5f"%x for x in [A[k].sum(),b[k],B[:,k].min(),B[:,k].max(),*D[:,k]]])
print("\nLP source-winner region: min/max target edit shift")
for j,c in enumerate(targets):
    d=D[j]; keep=np.arange(20)!=c
    cons=B[keep]-B[c]
    rhs=cb[c]-cb[keep]
    res=[]
    for s in [1,-1]:
        sol=linprog(s*d,A_ub=cons,b_ub=rhs,bounds=(0,None),method="highs")
        res.append((sol.status, s*sol.fun if sol.success else sol.message))
    print(j,res)
