# WHY: Solve a global LP over the entire box and certify its optimum with exact rational dual bounds.
import numpy as np, sympy as sp, pickle
from scipy.optimize import linprog
with open("/work/formula.pkl","rb") as f: d=pickle.load(f)
A=sp.Matrix([t["a"] for t in d["abs_terms"]])
b=sp.Matrix([t["b"] for t in d["abs_terms"]])
w=sp.Matrix([-t["coefficient"] for t in d["abs_terms"]])
c=sp.Matrix(d["c"])
alpha=d["alpha"]
assert all(v==0 for v in d["qlinear"])
assert A.det()!=0
Af=np.array(A,dtype=float)
bf=np.array(b,dtype=float).ravel()
wf=np.array(w,dtype=float).ravel()
cf=np.array(c,dtype=float).ravel()
obj=np.r_[-cf, float(alpha)*wf]
aub=np.vstack([np.column_stack([Af,-np.eye(12)]),
               np.column_stack([-Af,-np.eye(12)])])
bub=np.r_[-bf,bf]
lp=linprog(obj,A_ub=aub,b_ub=bub,bounds=[(-1,1)]*12+[(0,None)]*12,
           method="highs",options={"dual_feasibility_tolerance":1e-9,
                                  "primal_feasibility_tolerance":1e-9})
assert lp.success,lp.message
print("Global LP:",lp.message)
print("LP optimum:",float(d["constant"]+alpha*d["qconst"])-lp.fun)
print("LP witness:",lp.x[:12])

# Exact primal/dual certificate: x0 solves A*x0=-b, A.T*v=c,
# and |v_i| <= alpha*w_i bounds every affine perturbation by its L1 penalty.
x0=A.inv()*(-b)
v=A.T.inv()*c
assert A*x0 == -b
assert A.T*v == c
assert all(-1<=xi<=1 for xi in x0)
slack=[alpha*wi-abs(vi) for wi,vi in zip(w,v)]
assert all(si>=0 for si in slack)
peak_bound=d["constant"]-(v.T*b)[0]+alpha*d["qconst"]
baseline_bound=d["constant"]+sum(abs(ci) for ci in c)
assert peak_bound>baseline_bound
print("Exact box witness:",list(x0))
print("Exact dual minimum slack:",min(slack))
print("Dual maximum |v_i|/(alpha*w_i):",float(max(abs(vi)/(alpha*wi) for wi,vi in zip(w,v))))
print("Certified peak maximum:",peak_bound,"=",float(peak_bound))
print("Certified baseline maximum:",baseline_bound,"=",float(baseline_bound))
maximiser=np.array(x0,dtype=np.float64).ravel()
maximum=np.array([float(peak_bound)],dtype=np.float64)
np.savez("/work/answer.npz",maximiser=maximiser,maximum=maximum)
np.save("/work/witness.npy",maximiser.reshape(1,12))
with open("/work/certificate.pkl","wb") as f:
    pickle.dump(dict(x=x0,dual=v,slack=slack,maximum=peak_bound,
                     baseline=baseline_bound,lp_result=lp),f)
print("Saved /work/answer.npz")
