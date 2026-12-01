# WHY: Complete the global proof by certifying infeasible branches as well as feasible-branch upper bounds, using exact rational arithmetic.
from pathlib import Path
code = r'''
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
for n in special:
    assert all(v <= 0 for j,v in n["expr"].items() if j in pids)
    assert all(v >= 0 for j,v in n["expr"].items() if j in sids)
assert not (pids & set(output))
assert all(output.get(j,F(0)) >= 0 for j in sids)

baseids = list(range(12)) + [n["id"] for n in primitive]
bp = {j:i for i,j in enumerate(baseids)}
K = len(baseids)
blo = [F(-1)]*12 + [F(0)]*len(primitive)
bhi = [F(1)]*12 + [
    max(F(0),n["expr"].get(-1,F(0))+
        sum(abs(v) for j,v in n["expr"].items() if j != -1))
    for n in primitive]
BA, BB = [], []
for n in primitive:
    row = [F(0)]*K
    for j,v in n["expr"].items():
        if j != -1:
            row[bp[j]] = v
    row[bp[n["id"]]] = F(-1)
    BA.append(row); BB.append(-n["expr"].get(-1,F(0)))

def solve_certified(c, const, A, b, lo, hi, presolve=True):
    Af, bf = np.array(A,dtype=float), np.array(b,dtype=float)
    scale = np.maximum(1.,np.max(np.abs(Af),axis=1))
    res = linprog(-np.array(c,dtype=float),
                  A_ub=Af/scale[:,None],b_ub=bf/scale,
                  bounds=[(float(l),float(u)) for l,u in zip(lo,hi)],
                  method="highs",
                  options={"primal_feasibility_tolerance":1e-9,
                           "dual_feasibility_tolerance":1e-9,
                           "presolve":presolve})
    if not res.success:
        return res,None,None
    lam = [F(max(0.,float(-m/s))).limit_denominator(10**10)
           for m,s in zip(res.ineqlin.marginals,scale)]
    residual = list(c)
    upper = const
    for row,bi,lm in zip(A,b,lam):
        if lm:
            upper += lm*bi
            for i,v in enumerate(row):
                if v:
                    residual[i] -= lm*v
    upper += sum(r*(h if r >= 0 else l) for r,l,h in zip(residual,lo,hi))
    return res,upper,lam

caps, cap_certificates = {},{}
for n in special:
    c = [F(0)]*K
    const = n["expr"].get(-1,F(0))
    for j,v in n["expr"].items():
        if j != -1:
            if j in sids:
                const += v*caps[j]
            else:
                c[bp[j]] += v
    res,bound,lam = solve_certified(c,const,BA,BB,blo,bhi)
    assert bound is not None
    den = 2**42
    cap = F(0) if bound <= 0 else F(-((-bound.numerator*den)//bound.denominator),den)
    caps[n["id"]] = cap
    cap_certificates[n["id"]] = {"upper":bound,"lambda":lam}

live = [n for n in special if caps[n["id"]] > 0]
allids = baseids+[n["id"] for n in live]
ap = {j:i for i,j in enumerate(allids)}
V = len(allids)
lo = blo+[F(0)]*len(live)
hi = bhi+[caps[n["id"]] for n in live]
baseA = [row+[F(0)]*len(live) for row in BA]
c = [output.get(j,F(0)) for j in allids]
const = output.get(-1,F(0))
branch_rows,branch_rhs = [],[]
for n in live:
    row = [F(0)]*V
    row[ap[n["id"]]] = F(1)
    for j,v in n["expr"].items():
        if j != -1 and j in ap:
            row[ap[j]] -= v
        elif j != -1:
            assert caps[j] == 0
    branch_rows.append(row)
    branch_rhs.append(n["expr"].get(-1,F(0)))

def main():
    certificates,exclusions,unresolved = [],[],[]
    best_value,best_bits,best_witness = -np.inf,None,None
    t0 = time.time()
    for bits in itertools.product((0,1),repeat=len(live)):
        A,b,upper = list(baseA),list(BB),list(hi)
        for k,bit in enumerate(bits):
            if bit:
                A.append(branch_rows[k]); b.append(branch_rhs[k])
            else:
                upper[K+k] = F(0)
        res,bound,lam = solve_certified(c,const,A,b,lo,upper)
        if bound is None:
            # Phase I always has a feasible point. A negative upper bound on
            # -s proves every point requires positive constraint relaxation.
            slackcap = max(F(1),max(
                sum(v*(h if v >= 0 else l) for v,l,h in zip(row,lo,upper))-bi
                for row,bi in zip(A,b)))
            AS = [row+[F(-1)] for row in A]
            phase,neg_slack_bound,phase_lam = solve_certified(
                [F(0)]*V+[F(-1)],F(0),AS,b,lo+[F(0)],upper+[slackcap])
            assert neg_slack_bound is not None, phase.message
            if neg_slack_bound < 0:
                exclusions.append((bits,neg_slack_bound,phase_lam))
                continue
            # If floating-point infeasibility was inconclusive, use an
            # outward relaxation; its exact dual bound still bounds the branch.
            delta = F(1,2**30)
            relaxed_b = [bi+delta for bi in b]
            res,bound,lam = solve_certified(c,const,A,relaxed_b,lo,upper,presolve=False)
            if bound is None:
                unresolved.append((bits,str(res.message),neg_slack_bound))
                continue
            certificates.append((bits,bound,lam,delta))
        else:
            certificates.append((bits,bound,lam,F(0)))
        value = -res.fun+float(const)
        if value > best_value:
            best_value,best_bits,best_witness = value,bits,res.x[:12].copy()

    with open("/work/region_certificate.pkl","rb") as f:
        regional = pickle.load(f)
    lower = F(str(regional["maximum"]))
    global_upper = max(item[1] for item in certificates)
    proof = {"caps":caps,"cap_certificates":cap_certificates,
             "branch_certificates":certificates,"exclusions":exclusions,
             "unresolved":unresolved,"global_upper":global_upper,"exact_lower":lower,
             "live_nodes":[n["id"] for n in live]}
    with open("/work/global_certificate.pkl","wb") as f:
        pickle.dump(proof,f)
    print("Certified feasible/relaxed branches:",len(certificates))
    print("Rationally certified infeasible branches:",len(exclusions))
    print("Unresolved:",unresolved[:5],"count:",len(unresolved))
    print("Best LP objective:",best_value,"branch:",best_bits)
    print("LP witness:",best_witness.tolist())
    print("Exact lower:",lower)
    print("Certified upper:",float(global_upper))
    print("Certified bracket width:",float(global_upper-lower))
    print("Elapsed:",time.time()-t0)
    assert not unresolved
    assert len(certificates)+len(exclusions) == 2**len(live)
    assert global_upper >= lower
    assert global_upper-lower < F(1,10**7)

if __name__ == "__main__":
    main()
'''
Path("/work/global_proof.py").write_text(code)
exec(compile(code,"/work/global_proof.py","exec"))
