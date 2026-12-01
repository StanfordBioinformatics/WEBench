# WHY: Verify full-domain LP primal/dual certificates exactly, then save their optimal witness.
import numpy as np, sympy as sp, json
from pathlib import Path
names=["inactive_44","inactive_46","inactive_47","inactive_73_0","inactive_73_1",
       "branch_0","branch_1","branch_2"]
certs={}
def exact_matrix(a):
    a=np.asarray(a)
    return sp.Matrix(a.shape[0],a.shape[1],
                     lambda i,j:sp.Rational(float(a[i,j])))
def exact_vector(a):
    return sp.Matrix([sp.Rational(float(v)) for v in a])
for name in names:
    Q=np.load("/work/"+name+".npz")
    n=len(Q["obj"]); E=np.eye(n)
    G=np.vstack([Q["A"],E[:12],-E])
    h=np.r_[Q["b"],np.ones(12),np.ones(12),np.zeros(n-12)]
    dual=np.r_[Q["dual_ineq"],Q["dual_upper"][:12],-Q["dual_lower"]]
    active=np.flatnonzero(np.abs(G@Q["solution"]-h)<1e-7)
    Ge=exact_matrix(G); he=exact_vector(h); ce=exact_vector(Q["obj"])
    independent=Ge[list(active),:].T.rref()[1]
    chosen=[int(active[j]) for j in independent]
    assert len(chosen)==n,(name,len(chosen),n)
    z=Ge[chosen,:].inv()*he[chosen,:]
    assert all(t<=0 for t in Ge*z-he),(name,"primal infeasible")
    support=list(map(int,np.flatnonzero(np.abs(dual)>1e-8)))
    lam,params=Ge[support,:].T.gauss_jordan_solve(ce)
    if params.rows:
        lam=lam.subs({p:0 for p in params})
    assert all(t<=0 for t in lam),(name,"dual sign")
    assert Ge[support,:].T*lam==ce
    primal=(ce.T*z)[0]
    dualval=(he[support,:].T*lam)[0]
    assert primal==dualval,(name,"duality gap")
    value=sp.Rational(float(Q["constant"]))-primal
    certs[name]={"maximum":str(value),"primal":[str(v) for v in z],
                 "dual_support":support,"dual":[str(v) for v in lam]}
    print(name,"exact maximum",value,"=",float(value))
    if name=="branch_2":
        winner=z; maximum=value
assert all(sp.Rational(certs[s]["maximum"])<0 for s in names[:5])
assert maximum>sp.Rational(certs["branch_0"]["maximum"])
assert maximum>sp.Rational(certs["branch_1"]["maximum"])
x=np.array([float(t) for t in winner[:12]],dtype=np.float64)
np.savez("/work/answer.npz",maximiser=x,maximum=np.array([float(maximum)],dtype=np.float64))
np.save("/work/verification_input.npy",x[None,:])
Path("/work/lp_certificates.json").write_text(json.dumps(certs,indent=2))
print("Exact maximiser:",list(winner[:12]))
print("Saved /work/answer.npz")
