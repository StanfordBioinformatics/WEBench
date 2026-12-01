# WHY: Compute whole-domain LP bounds and construct a global MILP; its optimum and witness are permitted exact/bounding analysis.
import pickle, time
import numpy as np
from scipy.optimize import linprog, milp, Bounds, LinearConstraint
from scipy.sparse import csr_matrix
import importlib.util

with open("/work/reduced.pkl", "rb") as f:
    model = pickle.load(f)
nodes, output = model["nodes"], model["output"]
ids = list(range(12)) + [n["id"] for n in nodes]
pos = {j: i for i, j in enumerate(ids)}
N = len(ids)
def affine(expr):
    a = np.zeros(N)
    for j, v in expr.items():
        if j != -1:
            a[pos[j]] = float(v)
    return a, float(expr.get(-1, 0))

# Triangular LP relaxations are added in topological order.
lb = np.r_[np.full(12, -1.), np.zeros(N-12)]
ub = np.r_[np.ones(12), [float(model["bounds"][j][1]) for j in ids[12:]]]
A, rhs, pre = [], [], []
lp_opts = {"primal_feasibility_tolerance": 1e-9, "dual_feasibility_tolerance": 1e-9}
for n in nodes:
    a, b = affine(n["expr"])
    kwargs = dict(A_ub=np.array(A) if A else None,
                  b_ub=np.array(rhs) if A else None,
                  bounds=list(zip(lb, ub)), method="highs", options=lp_opts)
    rmin = linprog(a, **kwargs)
    rmax = linprog(-a, **kwargs)
    assert rmin.success and rmax.success, (rmin.message, rmax.message)
    low, high = rmin.fun+b, -rmax.fun+b
    pad = 1e-8 * max(1., abs(low), abs(high))
    low, high = low-pad, high+pad
    pre.append((low, high))
    p = pos[n["id"]]
    ub[p] = max(0., high)
    if high <= 0:
        ub[p] = 0.
    elif low >= 0:
        lb[p] = low
        row = a.copy(); row[p] -= 1
        A += [row, -row]; rhs += [-b, b]
    else:
        row = a.copy(); row[p] -= 1
        A.append(row); rhs.append(-b)
        slope = high/(high-low)
        row = -slope*a; row[p] += 1
        A.append(row); rhs.append(slope*(b-low))
    print(f"r{n['id']}: [{low:.12g}, {high:.12g}]")

c, constant = affine(output)
relax = linprog(-c, A_ub=np.array(A), b_ub=np.array(rhs),
                bounds=list(zip(lb, ub)), method="highs", options=lp_opts)
print("Global LP upper bound:", -relax.fun + constant)
# Scale each hidden variable by its LP upper bound.
scales = np.r_[np.ones(12), np.maximum(ub[12:], 1e-6)]
unstable = [i for i,(l,u) in enumerate(pre) if l < 0 < u]
binary_pos = {i: N+k for k,i in enumerate(unstable)}
NV = N+len(unstable)
rows, lower, upper = [], [], []
def add(row, lo=-np.inf, hi=np.inf):
    rows.append(row); lower.append(lo); upper.append(hi)
for i,n in enumerate(nodes):
    a,b = affine(n["expr"])
    a = a*scales
    p = pos[n["id"]]
    l,u = pre[i]
    if u <= 0:
        continue
    if l >= 0:
        row = np.zeros(NV); row[:N] = a; row[p] -= scales[p]
        add(row, -b, -b)
    else:
        z = binary_pos[i]
        row = np.zeros(NV); row[:N] = a; row[p] -= scales[p]
        add(row, hi=-b)
        row = -row; row[z] = -l
        add(row, hi=b-l)
        row = np.zeros(NV); row[p] = scales[p]; row[z] = -u
        add(row, hi=0.)
# Normalize constraints for numerical conditioning.
AA = np.array(rows)
LL, UU = np.array(lower), np.array(upper)
row_scales = np.maximum(1., np.max(np.abs(AA), axis=1))
AA /= row_scales[:,None]; LL /= row_scales; UU /= row_scales
cc = np.r_[-c*scales, np.zeros(len(unstable))]
vl = np.r_[lb/scales, np.zeros(len(unstable))]
vu = np.r_[ub/scales, np.ones(len(unstable))]
integ = np.r_[np.zeros(N, dtype=int), np.ones(len(unstable), dtype=int)]
np.savez("/work/milp_model.npz", A=AA, lower=LL, upper=UU, c=cc,
         vl=vl, vu=vu, integrality=integ, scales=scales, pre=np.array(pre),
         ids=np.array(ids), unstable=np.array(unstable), constant=np.array(constant))
print("Variables:", NV, "binary:", len(unstable))
t0 = time.time()
res = milp(cc, integrality=integ, bounds=Bounds(vl,vu),
           constraints=LinearConstraint(csr_matrix(AA), LL, UU),
           options={"time_limit": 120., "mip_rel_gap": 1e-10, "disp": True})
print("Elapsed:", time.time()-t0)
print(res)
if res.x is not None:
    np.savez("/work/milp_result.npz", solution=res.x,
             maximum=np.array([-res.fun+constant]),
             dual_bound=np.array([-res.mip_dual_bound+constant]))
    print("Witness:", res.x[:12].tolist())
    print("Objective:", -res.fun+constant)
print("Other solver modules:", {n: importlib.util.find_spec(n) is not None
                                for n in ("highspy", "gurobipy", "pyscipopt", "z3")})
