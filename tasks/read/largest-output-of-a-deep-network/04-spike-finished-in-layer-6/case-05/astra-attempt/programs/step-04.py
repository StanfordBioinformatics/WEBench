# WHY: Globally maximize the weight-derived symbolic network using an exact
# ReLU MILP formulation, with full-domain LP bounds supplying big-M constants.
import numpy as np, scipy, time, warnings
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import csr_matrix

d = np.load("/work/reduced.npz")
bd = np.load("/work/lp_bounds.npz")
A, c, L, U = d["A"].copy(), d["c"].copy(), bd["L"], bd["U"]
dead = U < 0
A[:,13+np.flatnonzero(dead)] = 0
c[13+np.flatnonzero(dead)] = 0
needed = set(np.flatnonzero(c[13:]))
for i in range(len(A)-1,-1,-1):
    if i in needed:
        needed.update(np.flatnonzero(A[i,13:]))
ids = np.array(sorted(needed),dtype=int)
cols = np.r_[np.arange(13),13+ids]
A, c, L, U = A[ids][:,cols], c[cols], L[ids], U[ids]
m = len(A); n = 12+m
np.savez("/work/compact.npz", A=A,c=c,L=L,U=U,ids=ids,origins=d["origins"][ids])
print("Scipy:", scipy.__version__, "remaining atoms:",m, "old indices:",ids)
print("Objective constant:",c[0])
for i,a in enumerate(A):
    print("atom",i,"old",ids[i],"bounds",L[i],U[i],"objective coeff",c[13+i])
nv=n+m
rows=[]; rhs=[]
for i,a in enumerate(A):
    e=np.zeros(nv); e[12+i]=1
    v=np.zeros(nv); v[:n]=a[1:]
    row=v-e
    rows.append(row); rhs.append(-a[0])
    row=e-v; row[n+i]=-L[i]
    rows.append(row); rhs.append(a[0]-L[i])
    row=e.copy(); row[n+i]=-U[i]
    rows.append(row); rhs.append(0)
obj=np.zeros(nv); obj[:n]=-c[1:]
lb=np.r_[np.full(12,-1.),np.zeros(m),np.zeros(m)]
ub=np.r_[np.ones(12),np.maximum(U,0),np.ones(m)]
integrality=np.r_[np.zeros(n),np.ones(m)]
mat=csr_matrix(np.array(rows))
np.savez("/work/milp_model.npz", matrix=np.array(rows),rhs=rhs,obj=obj,lb=lb,ub=ub,integrality=integrality)
t=time.time()
r=milp(obj,integrality=integrality,bounds=Bounds(lb,ub),
       constraints=LinearConstraint(mat,-np.inf,np.array(rhs)),
       options={"time_limit":180.0,"mip_rel_gap":1e-10,"mip_abs_gap":1e-9,
                "mip_feasibility_tolerance":1e-9,"primal_feasibility_tolerance":1e-9,
                "dual_feasibility_tolerance":1e-9,"threads":2})
print(r)
print("Elapsed:",time.time()-t)
if r.x is not None:
    print("MILP maximum:",-r.fun+c[0], "maximiser:",r.x[:12])
    np.savez("/work/milp_result.npz", solution=r.x, maximum=np.array([-r.fun+c[0]]),
             bound=np.array([-r.mip_dual_bound+c[0]]))
