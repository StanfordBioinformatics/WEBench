# WHY: Compute valid full-domain LP bounds for the symbolic ReLU DAG.
# These are optimization bounds, not evaluations at selected inputs.
import numpy as np
from scipy.optimize import linprog
import time
d = np.load("/work/reduced.npz")
A, c = d["A"], d["c"]
m = len(A); n = 12+m
bounds = [(-1.0,1.0)]*12 + [(0.0,None)]*m
rows, rhs, eqs, erhs = [], [], [], []
L = np.empty(m); U = np.empty(m)
t = time.time()
def lp(obj):
    r = linprog(obj, A_ub=np.array(rows) if rows else None,
                b_ub=np.array(rhs) if rows else None,
                A_eq=np.array(eqs) if eqs else None,
                b_eq=np.array(erhs) if eqs else None,
                bounds=bounds, method="highs")
    if not r.success: raise RuntimeError(r.message)
    return r
for i, a in enumerate(A):
    lo = lp(a[1:]).fun + a[0]
    hi = -lp(-a[1:]).fun + a[0]
    # Conservative padding for the floating-point LP optima.
    pad = 1e-8*(1+max(abs(lo),abs(hi)))
    L[i], U[i] = lo-pad, hi+pad
    e = np.zeros(n); e[12+i] = 1.0
    bounds[12+i] = (0.0, max(0.0,U[i]))
    if L[i] >= 0:
        eqs.append(e-a[1:]); erhs.append(a[0])
        phase = "active"
    elif U[i] <= 0:
        eqs.append(e); erhs.append(0.0)
        phase = "inactive"
    else:
        rows.append(a[1:]-e); rhs.append(-a[0])
        slope = U[i]/(U[i]-L[i])
        rows.append(e-slope*a[1:]); rhs.append(slope*(a[0]-L[i]))
        phase = "mixed"
    print(i, tuple(d["origins"][i]), "bounds", round(lo,9), round(hi,9), phase)
r = lp(-c[1:])
print("Output LP upper bound:", -r.fun+c[0])
print("Time:", time.time()-t)
np.savez("/work/lp_bounds.npz", L=L, U=U,
         Aub=np.array(rows).reshape(-1,n), bub=np.array(rhs),
         Aeq=np.array(eqs).reshape(-1,n), beq=np.array(erhs),
         lb=np.array([q[0] for q in bounds]), ub=np.array([q[1] for q in bounds]))
