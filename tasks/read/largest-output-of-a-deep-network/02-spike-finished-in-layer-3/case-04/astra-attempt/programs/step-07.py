# WHY: Independently certify the global maximum through full-box concave-branch LPs.
import numpy as np
from scipy.optimize import linprog
S=np.load("/work/symbolic.npz")
defs=S["defs"]; out=S["out"]; D=len(out)
opts={"primal_feasibility_tolerance":1e-9,"dual_feasibility_tolerance":1e-9}
def branch28(expr, active):
    e=expr.copy(); a=e[13+28]; e[13+28]=0.
    if active: e+=a*defs[28]
    return e
def concave_max(expr, name):
    ids=np.flatnonzero(expr[13:])
    assert np.all(expr[13+ids]<0), (name,expr[13+ids])
    assert all(not np.any(defs[j,13:]) for j in ids)
    n=12+len(ids)
    obj=-np.r_[expr[:12],expr[13+ids]]
    A=np.zeros((len(ids),n)); b=np.zeros(len(ids))
    for i,j in enumerate(ids):
        A[i,:12]=defs[j,:12]; A[i,12+i]=-1.; b[i]=-defs[j,12]
    res=linprog(obj,A_ub=A if len(ids) else None,
                b_ub=b if len(ids) else None,
                bounds=[(-1.,1.)]*12+[(0.,None)]*len(ids),
                method="highs",options=opts)
    assert res.success,res.message
    val=-res.fun+expr[12]
    print(name,"maximum",repr(val))
    np.savez("/work/"+name+".npz",A=A,b=b,obj=obj,constant=expr[12],
             solution=res.x,maximum=val,ids=ids,
             dual_ineq=res.ineqlin.marginals,
             dual_lower=res.lower.marginals,dual_upper=res.upper.marginals)
    return val,res.x
for j in [44,46,47]:
    val,_=concave_max(defs[j],"inactive_"+str(j))
    assert val<0
for active in [False,True]:
    val,_=concave_max(branch28(defs[73],active),"inactive_73_"+str(int(active)))
    assert val<0
base=out.copy()
base[13:]=0.
v0,x0=concave_max(base,"branch_0")
v1,x1=concave_max(branch28(base+out[13+51]*defs[51],False),"branch_1")
v2,x2=concave_max(branch28(base+out[13+51]*defs[51],True),"branch_2")
best=int(np.argmax([v0,v1,v2]))
print("Winning branch:",best)
print("Witness:",repr([x0,x1,x2][best][:12]))
np.save("/work/winning_branch.npy",np.array(best))
