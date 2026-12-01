# WHY: Bound and maximize the globally equivalent symbolic network over the full box by LP/MILP.
import numpy as np
from scipy.optimize import linprog, milp, Bounds, LinearConstraint
from scipy.sparse import csc_matrix
S=np.load("/work/symbolic.npz")
ids=S["needed"].astype(int); m=len(ids); n=12+m
P=np.zeros((m,n)); bias=np.zeros(m)
for i,j in enumerate(ids):
    d=S["defs"][j]
    P[i,:12]=d[:12]; P[i,12:]=d[13+ids]; bias[i]=d[12]
c=np.r_[S["out"][:12],S["out"][13+ids]]
c0=float(S["out"][12])
bounds=[(-1.,1.)]*12+[(0.,None)]*m
A=[]; rhs=[]; lows=[]; ups=[]
lpopt={"dual_feasibility_tolerance":1e-9,"primal_feasibility_tolerance":1e-9}
for i in range(m):
    p=P[i]; b=bias[i]
    kwargs=dict(A_ub=np.array(A) if A else None,
                b_ub=np.array(rhs) if rhs else None,
                bounds=bounds,method="highs",options=lpopt)
    rlo=linprog(p,**kwargs); rhi=linprog(-p,**kwargs)
    assert rlo.success and rhi.success,(i,rlo.message,rhi.message)
    low=rlo.fun+b; up=-rhi.fun+b
    pad=1e-8*max(1.,abs(low),abs(up))
    low-=pad; up+=pad
    lows.append(low); ups.append(up)
    bounds[12+i]=(max(0.,low),max(0.,up))
    e=np.zeros(n); e[12+i]=1.
    A.append(p-e); rhs.append(-b)
    if low>=0:
        A.append(e-p); rhs.append(b)
    elif up>0:
        alpha=up/(up-low)
        A.append(e-alpha*p); rhs.append(alpha*(b-low))
    print("r",int(ids[i]),"preactivation bounds",low,up)
A=np.array(A); rhs=np.array(rhs); lows=np.array(lows); ups=np.array(ups)
relax=linprog(-c,A_ub=A,b_ub=rhs,bounds=bounds,method="highs",options=lpopt)
print("Global LP upper bound:",-relax.fun+c0)
N=n+m
Am=[np.r_[row,np.zeros(m)] for row in A]; bm=list(rhs)
for i,(low,up) in enumerate(zip(lows,ups)):
    if low>=0 or up<=0: continue
    row=np.zeros(N); row[12+i]=1.; row[n+i]=-up
    Am.append(row); bm.append(0.)
    row=np.zeros(N); row[:n]=-P[i]; row[12+i]+=1.; row[n+i]=-low
    Am.append(row); bm.append(bias[i]-low)
Am=np.array(Am); bm=np.array(bm)
lb=np.array([v[0] for v in bounds]+[0.]*m)
ub=np.array([v[1] for v in bounds]+[1.]*m)
integrality=np.r_[np.zeros(n),np.ones(m)]
obj=np.r_[-c,np.zeros(m)]
np.savez("/work/optimization_model.npz",P=P,bias=bias,c=c,c0=c0,
         ids=ids,lows=lows,ups=ups,A=Am,b=bm,lb=lb,ub=ub,
         integrality=integrality,obj=obj,relaxA=A,relaxb=rhs)
res=milp(obj,integrality=integrality,bounds=Bounds(lb,ub),
         constraints=LinearConstraint(csc_matrix(Am),-np.inf,bm),
         options={"time_limit":180., "mip_rel_gap":0.,
                  "mip_feasibility_tolerance":1e-9,"threads":2})
print("MILP status:",res.message)
print("MILP result:",res)
if res.x is not None:
    print("Maximum candidate:",-res.fun+c0)
    print("Maximiser witness:",res.x[:12])
    np.savez("/work/milp_result.npz",solution=res.x,objective=res.fun,
             maximum=-res.fun+c0,dual_bound=getattr(res,"mip_dual_bound",np.nan))
