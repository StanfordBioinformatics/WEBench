# WHY: Certify all global LP branch upper bounds in exact rational arithmetic,
# and verify the winning LP primal witness against its linear constraints.
import numpy as np, pickle, sympy as sp
from fractions import Fraction
with open("/work/lp_solutions.pkl","rb") as f: L=pickle.load(f)
def Q(x):
    if isinstance(x,Fraction): return sp.Rational(x.numerator,x.denominator)
    return sp.Rational(float(x))
certs=[]
for d in L["results"]:
    r=d["result"]; n=len(d["c"])
    G=list(d["A"].copy()); h=list(d["b"].copy())
    mu=list(-r.ineqlin.marginals)
    for i in range(n):
        row=np.zeros(n); row[i]=-1
        G.append(row); h.append(1. if i<12 else 0.)
        mu.append(r.lower.marginals[i])
        if i<12:
            row=np.zeros(n); row[i]=1
            G.append(row); h.append(1.)
            mu.append(-r.upper.marginals[i])
    G=np.array(G); h=np.array(h); mu=np.array(mu)
    support=np.flatnonzero(mu>1e-10)
    R=sp.Matrix([[Q(v) for v in G[i]] for i in support])
    c=sp.Matrix([Q(v) for v in d["c"]])
    lam,params=R.T.gauss_jordan_solve(-c)
    if len(params):
        lam=lam.subs({p:0 for p in params})
    assert R.T*lam == -c
    assert all(v>=0 for v in lam), (d["mask"],lam)
    dual_upper=Q(d["constant"])+(lam.T*sp.Matrix([Q(h[i]) for i in support]))[0]
    certs.append(dict(mask=d["mask"],upper=dual_upper,support=support,multipliers=lam))
    print("Branch",d["mask"],"exact dual upper bound:",dual_upper,
          "decimal",float(dual_upper),"dual feasibility verified")
    if d["mask"]==L["best"]["mask"]:
        # The LP solver's witness is dyadic; recover it exactly, then certify it.
        x=sp.Matrix([sp.Rational(round(v*64),64) for v in r.x[:12]])
        z=x.col_join(sp.zeros(n-12,1))
        Gq=sp.Matrix([[Q(v) for v in row] for row in G])
        hq=sp.Matrix([Q(v) for v in h])
        assert all(v>=0 for v in hq-Gq*z)
        primal=Q(d["constant"])-(c.T*z)[0]
        assert primal==dual_upper,(primal,dual_upper)
        exact_point=x
        exact_maximum=primal
assert exact_maximum==max(c["upper"] for c in certs)
point=np.array([float(v) for v in exact_point],dtype=np.float64)
maximum=np.array([float(exact_maximum)],dtype=np.float64)
np.savez("/work/answer.npz",maximiser=point,maximum=maximum)
np.save("/work/verify_inputs.npy",point[None,:])
with open("/work/exact_certificates.pkl","wb") as f:
    pickle.dump(dict(certs=certs,point=exact_point,maximum=exact_maximum),f)
print("Certified global maximum:",exact_maximum, "=",float(exact_maximum))
print("Exact maximizing point:",list(exact_point))
print("Wrote /work/answer.npz and /work/verify_inputs.npy")
