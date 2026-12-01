# WHY: Solve a weight-only routing problem for a shared ReLU gate; no examples or EXECUTE results enter this optimization.
import numpy as np
from scipy.optimize import linprog
A=W["fc1_w"]; b=W["fc1_b"]; B=W["fc2_w"]
Bc=B-B.mean(0,keepdims=True)
# Nonnegative g gives this conservative incoming coefficient bound.
incoming=np.linalg.norm(np.maximum(A,0),axis=1)+np.maximum(b,0)
cost=incoming*np.linalg.norm(Bc,axis=0)+1e-6
desired=np.array([-1.,0.,0.,1.])
res=linprog(cost,A_eq=B[:3]-B[3],b_eq=desired[:3]-desired[3],
            bounds=(0,None),method="highs")
assert res.success, res.message
J=np.flatnonzero(res.x>1e-8)
coef=res.x[J]
assert len(J)<=4
print("selected units",J)
print("coefficients",coef)
print("centered routing",Bc[:,J]@coef)
print("incoming costs",cost[J])
print("original incoming sums",A[J].sum(1))
print("original biases",b[J])
print("fixed output columns\n",B[:,J])
np.savez("/work/routing.npz",J=J,coef=coef,desired=desired)
