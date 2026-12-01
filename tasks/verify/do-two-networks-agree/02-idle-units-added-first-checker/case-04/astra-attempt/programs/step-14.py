# WHY: Test feasibility of a weight-defined activation region by LP, enabling an exact smaller MILP.
import numpy as np
from scipy.optimize import linprog
s=dict(np.load("/work/algebra.npz")); al=dict(np.load("/work/alignment.npz"))
R1=s["reps1"];R2=s["reps2"]
n1=len(R1)
E1=R1[:,1:17]; C1=R1[:,0]
E2=np.hstack([R2[:,1:17],R2[:,17:17+n1]]); C2=R2[:,0]
changed=[(int(bg),int(ag)) for bg,ag in al["map2"] if bg!=ag]
print("Changed pairs",len(changed))
# Variables x, t >= relu(first affine), and common margin q.
A=np.hstack([E1,-np.eye(n1),np.zeros((n1,1))])
b=-C1
for bg,ag in changed:
    A=np.vstack([A,np.r_[-E2[bg],1.]])
    b=np.r_[b,C2[bg]]
obj=np.zeros(17+n1);obj[-1]=-1.
res=linprog(obj,A_ub=A,b_ub=b,bounds=[(-1,1)]*16+[(0,None)]*n1+[(None,None)],method="highs")
print("Common activation region LP:",res.message)
if res.success:
    print("Maximum common pre-activation margin:",-res.fun)
    np.savez("/work/common_region.npz",changed=np.array(changed),
             margin=np.array(-res.fun))
