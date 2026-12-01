# WHY: Globally optimize an algebraically equivalent max-of-three-branches expression
# by linear programming, eliminating MILP integrality tolerances.
import numpy as np, pickle
from fractions import Fraction as F
from scipy.optimize import linprog

S=pickle.load(open("/work/symbolic.pkl","rb"))
R=np.load("/work/reduced.npz")
defs=S["defs"]
zeros={56,80,81,82}
for j in zeros:
    i=list(R["ids"]).index(j)
    assert R["U"][i]<0
base={j:v for j,v in S["output"].items() if j<12}
assert set(j for j in S["output"] if j>=12)==zeros|{76}
coef=S["output"][76]
inner=defs[34]["affine"].copy()
outer=defs[76]["affine"].copy()
a=outer.pop(34)
assert a>0 and coef>0
def add(dst,src,s):
    for j,v in src.items():
        dst[j]=dst.get(j,F(0))+s*v
        if not dst[j]: del dst[j]
branches=[base.copy(),base.copy(),base.copy()]
add(branches[1],outer,coef)
add(branches[2],outer,coef)
add(branches[2],inner,coef*a)

results=[]
for t,expr in enumerate(branches):
    leaves=sorted(j for j in expr if j>=12)
    assert all(expr[j]<0 for j in leaves)
    assert all(all(k<12 for k in defs[j]["affine"]) for j in leaves)
    keys=list(range(12))+leaves
    c=np.array([-float(expr.get(j,0)) for j in keys])
    A=np.zeros((len(leaves),len(keys)));rhs=np.zeros(len(leaves))
    for q,j in enumerate(leaves):
        f=defs[j]["affine"]
        A[q,:12]=[float(f.get(k,0)) for k in range(12)]
        A[q,12+q]=-1
        rhs[q]=-float(f.get(-1,0))
    res=linprog(c,A_ub=A if len(A) else None,b_ub=rhs if len(A) else None,
                bounds=[(-1,1)]*12+[(0,None)]*len(leaves),
                method="highs",
                options={"dual_feasibility_tolerance":1e-9,
                         "primal_feasibility_tolerance":1e-9})
    assert res.success,res.message
    value=float(expr.get(-1,0))-res.fun
    print("Branch",t,"maximum",repr(value))
    print("witness",repr(res.x[:12]))
    print("leaf variables",res.x[12:])
    print("constraint marginals",res.ineqlin.marginals)
    print("lower marginals",res.lower.marginals)
    results.append(dict(expr=expr,leaves=leaves,result=res,A=A,rhs=rhs,c=c,value=value))
pickle.dump(results,open("/work/branch_lps.pkl","wb"))
