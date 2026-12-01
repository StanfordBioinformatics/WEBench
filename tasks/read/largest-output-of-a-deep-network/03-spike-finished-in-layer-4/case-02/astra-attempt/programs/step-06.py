# WHY: Certify global bounds using exact rational weak-duality certificates and enumerate the remaining nonlinear branches over the entire box.
import pickle, itertools, time
from fractions import Fraction as F
import numpy as np
from scipy.optimize import linprog

with open("/work/reduced.pkl", "rb") as f:
    model = pickle.load(f)
nodes, output = model["nodes"], model["output"]
primitive = [n for n in nodes if all(j < 12 for j in n["expr"])]
special = [n for n in nodes if n not in primitive]
pids = {n["id"] for n in primitive}
sids = {n["id"] for n in special}
# Verify the monotonicity needed for the branch formulation.
for n in special:
    for j,v in n["expr"].items():
        if j in pids:
            assert v <= 0, (n["id"],j,v)
        if j in sids:
            assert v >= 0, (n["id"],j,v)
assert not (pids & set(output))
assert all(output.get(j,F(0)) >= 0 for j in sids)

baseids = list(range(12)) + [n["id"] for n in primitive]
bp = {j:i for i,j in enumerate(baseids)}
K = len(baseids)
blo = [F(-1)]*12 + [F(0)]*len(primitive)
bhi = [F(1)]*12
for n in primitive:
    hi = n["expr"].get(-1,F(0)) + sum(abs(v) for j,v in n["expr"].items() if j != -1)
    bhi.append(max(F(0),hi))
BA, BB = [], []
for n in primitive:
    row = [F(0)]*K
    for j,v in n["expr"].items():
        if j != -1:
            row[bp[j]] = v
    row[bp[n["id"]]] = -1
    BA.append(row); BB.append(-n["expr"].get(-1,F(0)))

def solve_certified(c, const, A, b, lo, hi):
    # For any nonnegative lambda, exact weak duality gives:
    # c*v <= lambda*b + max_box (c-A.T*lambda)*v.
    Af = np.array(A,dtype=float)
    bf = np.array(b,dtype=float)
    scale = np.maximum(1., np.max(np.abs(Af),axis=1))
    res = linprog(-np.array(c,dtype=float),
                  A_ub=Af/scale[:,None], b_ub=bf/scale,
                  bounds=[(float(l),float(u)) for l,u in zip(lo,hi)],
                  method="highs",
                  options={"primal_feasibility_tolerance":1e-9,
                           "dual_feasibility_tolerance":1e-9})
    if not res.success:
        return res, None, None
    lam = [F(max(0.,float(-m/s))).limit_denominator(10**10)
           for m,s in zip(res.ineqlin.marginals,scale)]
    residual = list(c)
    certificate = const
    for row,bi,lm in zip(A,b,lam):
        if not lm:
            continue
        certificate += lm*bi
        for i,v in enumerate(row):
            if v:
                residual[i] -= lm*v
    certificate += sum(r*(h if r >= 0 else l)
                       for r,l,h in zip(residual,lo,hi))
    return res, certificate, lam

# Bound each special node using certified upper bounds of its parents.
caps, cap_certificates = {}, {}
for n in special:
    c = [F(0)]*K
    const = n["expr"].get(-1,F(0))
    for j,v in n["expr"].items():
        if j == -1:
            continue
        if j in sids:
            const += v*caps[j]
        else:
            c[bp[j]] += v
    res, bound, lam = solve_certified(c,const,BA,BB,blo,bhi)
    assert bound is not None, res.message
    if bound <= 0:
        cap = F(0)
    else:
        # Outward rounding keeps all subsequent bounds exact and compact.
        denominator = 2**42
        cap = F(-((-bound.numerator*denominator)//bound.denominator), denominator)
    caps[n["id"]] = cap
    cap_certificates[n["id"]] = {"upper":bound, "lambda":lam}
    print(f"r{n['id']}: certified preactivation upper {float(bound):.15g}, cap {float(cap):.15g}")

live = [n for n in special if caps[n["id"]] > 0]
print("Live special nodes:", [n["id"] for n in live])
assert len(live) <= 12
allids = baseids + [n["id"] for n in live]
ap = {j:i for i,j in enumerate(allids)}
V = len(allids)
lo = blo + [F(0)]*len(live)
hi = bhi + [caps[n["id"]] for n in live]
baseA = [row+[F(0)]*len(live) for row in BA]
c = [output.get(j,F(0)) for j in allids]
const = output.get(-1,F(0))
branch_rows, branch_rhs = [], []
for n in live:
    # Active branch: q <= preactivation. Inactive branch: q = 0.
    row = [F(0)]*V
    row[ap[n["id"]]] = F(1)
    for j,v in n["expr"].items():
        if j != -1 and j in ap:
            row[ap[j]] -= v
        elif j != -1:
            assert j in caps and caps[j] == 0
    branch_rows.append(row)
    branch_rhs.append(n["expr"].get(-1,F(0)))

t0 = time.time()
certificates, failed = [], []
best_value, best_bits, best_witness = -np.inf, None, None
for bits in itertools.product((0,1),repeat=len(live)):
    A, b = list(baseA), list(BB)
    upper = list(hi)
    for k,bit in enumerate(bits):
        if bit:
            A.append(branch_rows[k]); b.append(branch_rhs[k])
        else:
            upper[K+k] = F(0)
    res, bound, lam = solve_certified(c,const,A,b,lo,upper)
    if bound is None:
        failed.append((bits,res.status,res.message))
        continue
    value = -res.fun+float(const)
    certificates.append((bits,bound,lam))
    if value > best_value:
        best_value, best_bits, best_witness = value, bits, res.x[:12].copy()

print("LP branches:", len(certificates), "failed:",len(failed), "elapsed:",time.time()-t0)
if failed:
    print("Failures:", failed[:10])
assert not failed, "Every branch must have a rational upper-bound certificate"
global_upper = max(b for _,b,_ in certificates)
with open("/work/region_certificate.pkl", "rb") as f:
    region = pickle.load(f)
lower = F(str(region["maximum"]))
print("Best LP objective:", best_value)
print("Best branch:", best_bits)
print("LP witness:", best_witness.tolist())
print("Exact feasible lower bound:", lower)
print("Certified global upper bound (decimal):", float(global_upper))
print("Certified bracket width:", float(global_upper-lower))
assert global_upper >= lower
assert global_upper-lower < F(1,10**7)
with open("/work/global_certificate.pkl","wb") as f:
    pickle.dump({"caps":caps, "cap_certificates":cap_certificates,
                 "branch_certificates":certificates, "global_upper":global_upper,
                 "exact_lower":lower, "live_nodes":[n["id"] for n in live]},f)
