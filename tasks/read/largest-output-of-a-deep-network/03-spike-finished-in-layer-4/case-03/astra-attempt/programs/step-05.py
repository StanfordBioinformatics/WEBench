# WHY: Obtain domain-wide LP bounds and convex ReLU relaxations; this does not evaluate any chosen input.
import pickle, numpy as np
from scipy.optimize import linprog
from fractions import Fraction
with open("/work/reduced.pkl","rb") as f: S=pickle.load(f)
nodes=sorted(S["needed"])
ids=list(range(1,13))+nodes
idx={v:i for i,v in enumerate(ids)}
n=len(ids)
bounds=[(-1.,1.)]*12+[(0.,float(S["ranges"][v][1])) for v in nodes]
Au,bu,Ae,be=[],[],[],[]
prebounds={}
opts={"primal_feasibility_tolerance":1e-9,"dual_feasibility_tolerance":1e-9}
def solve(c):
    r=linprog(c,A_ub=np.array(Au) if Au else None,b_ub=np.array(bu) if bu else None,
              A_eq=np.array(Ae) if Ae else None,b_eq=np.array(be) if be else None,
              bounds=bounds,method="highs",options=opts)
    if not r.success: raise RuntimeError(r.message)
    return r
for v in nodes:
    a=S["defs"][v]; c=np.zeros(n); const=float(a.get(0,0))
    for u,q in a.items():
        if u: c[idx[u]]=float(q)
    l=solve(c).fun+const
    u=-solve(-c).fun+const
    margin=2e-9*(1+max(abs(l),abs(u)))
    l-=margin; u+=margin
    prebounds[v]=(l,u)
    h=np.zeros(n); h[idx[v]]=1.
    if u<=0:
        bounds[idx[v]]=(0.,0.)
        status="OFF"
    elif l>=0:
        bounds[idx[v]]=(l,u)
        Ae.append(h-c); be.append(const)
        status="ON"
    else:
        bounds[idx[v]]=(0.,u)
        Au.append(c-h); bu.append(-const)
        slope=u/(u-l)
        Au.append(h-slope*c); bu.append(slope*(const-l))
        status="mixed"
    print(v,S["origins"][v],"argument bounds",l,u,status)
obj=np.zeros(n)
for v,q in S["out"].items():
    if v: obj[idx[v]]=float(q)
relax=solve(-obj)
print("LP output upper bound:", -relax.fun+float(S["out"].get(0,0)))
print("Mixed ReLUs:",sum(l<0<u for l,u in prebounds.values()))
with open("/work/lp_bounds.pkl","wb") as f:
    pickle.dump(dict(ids=ids,idx=idx,bounds=bounds,prebounds=prebounds,
                     Au=Au,bu=bu,Ae=Ae,be=be,obj=obj),f)
