# WHY: Optimize the full activation region returned by the MILP, then recover and verify an exact rational LP optimum.
import pickle
import numpy as np
import sympy as sp
from fractions import Fraction as F
from scipy.optimize import linprog

with open("/work/reduced.pkl", "rb") as f:
    model = pickle.load(f)
P = np.load("/work/milp_model.npz")
R = np.load("/work/milp_result.npz")
N = len(P["ids"])
binary = dict(zip(P["unstable"].tolist(), np.rint(R["solution"][N:]).astype(int).tolist()))
forms = {i: {i: F(1)} for i in range(12)}
ineqs, labels, states = [], [], []
def add_scaled(out, expr, s):
    for j, v in expr.items():
        out[j] = out.get(j, F(0)) + s*v
        if not out[j]:
            del out[j]
def substitute(expr):
    out = {-1: expr[-1]} if -1 in expr else {}
    for j,v in expr.items():
        if j != -1:
            add_scaled(out, forms[j], v)
    return out
for i,n in enumerate(model["nodes"]):
    l,u = P["pre"][i]
    active = binary.get(i, int(l >= 0))
    expr = substitute(n["expr"])
    # All inequalities are represented as a*x <= b.
    row = [expr.get(j, F(0)) for j in range(12)]
    b = -expr.get(-1, F(0))
    if active:
        row = [-v for v in row]; b = -b
        forms[n["id"]] = expr
    else:
        forms[n["id"]] = {}
    ineqs.append((row,b)); labels.append(f"r{n['id']} {'active' if active else 'inactive'}")
    states.append(active)
for j in range(12):
    for sign in (-1,1):
        row = [F(0)]*12; row[j] = F(sign)
        ineqs.append((row,F(1))); labels.append(f"box x{j} sign {sign}")
obj = substitute(model["output"])
c = np.array([-float(obj.get(j,0)) for j in range(12)])
A = np.array([[float(v) for v in row] for row,b in ineqs])
b = np.array([float(b) for row,b in ineqs])
row_scale = np.maximum(1., np.max(np.abs(A),axis=1))
res = linprog(c, A_ub=A/row_scale[:,None], b_ub=b/row_scale,
              bounds=[(None,None)]*12, method="highs",
              options={"primal_feasibility_tolerance":1e-10,
                       "dual_feasibility_tolerance":1e-10})
assert res.success, res.message
print("Region LP maximum:", -res.fun+float(obj.get(-1,0)))
print("Region LP maximiser:", res.x.tolist())

# The LP dual identifies a basis of active constraints.
dual_support = list(np.flatnonzero(np.abs(res.ineqlin.marginals) > 1e-10))
active_rows = list(np.flatnonzero(np.abs(A@res.x-b) < 1e-7))
basis = []
for i in dual_support + active_rows:
    if i in basis:
        continue
    trial = sp.Matrix([ineqs[k][0] for k in basis+[i]])
    if trial.rank() > len(basis):
        basis.append(i)
    if len(basis) == 12:
        break
assert len(basis) == 12
B = sp.Matrix([ineqs[i][0] for i in basis])
bb = sp.Matrix([ineqs[i][1] for i in basis])
xq = B.inv()*bb
slacks = [sp.Rational(bi)-sum(sp.Rational(v)*xx for v,xx in zip(row,xq))
          for row,bi in ineqs]
assert min(slacks) >= 0, min(slacks)
g = sp.Matrix([obj.get(j,F(0)) for j in range(12)])
dual = B.T.inv()*g
print("Basis labels:", [labels[i] for i in basis])
print("Exact regional dual multipliers:", list(dual))
assert min(dual) >= 0, "Selected basis did not yield a dual certificate"
Mq = sp.Rational(obj.get(-1,F(0))) + (bb.T*dual)[0]
print("Exact regional maximiser:", list(xq))
print("Exact regional optimum:", Mq, "=", float(Mq))
print("Exact regional primal/dual certificate verified.")
with open("/work/region_certificate.pkl", "wb") as f:
    pickle.dump({"x": xq, "maximum": Mq, "states": states, "basis": basis,
                 "dual": dual, "ineqs": ineqs, "objective": obj}, f)
np.savez("/work/region_candidate.npz",
         maximiser=np.array([float(v) for v in xq],dtype=np.float64),
         maximum=np.array([float(Mq)],dtype=np.float64))
