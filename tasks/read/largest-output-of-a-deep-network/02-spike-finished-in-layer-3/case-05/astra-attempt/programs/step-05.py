# WHY: Correct the exact ReLU disjunction and solve the domain-wide MILP again,
# then verify linear constraint feasibility of the returned optimization certificate.
import numpy as np, pickle, time
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import csr_matrix

R=np.load("/work/reduced.npz")
P,b,L,U,obj=R["P"],R["b"],R["L"],R["U"],R["obj"]
m,n=P.shape
unstable=[i for i in range(m) if L[i]<0<U[i]]
binary={i:n+t for t,i in enumerate(unstable)}
nall=n+len(unstable)
lb=np.r_[-np.ones(12),np.zeros(m+len(unstable))]
ub=np.r_[np.ones(12),np.maximum(U,0),np.ones(len(unstable))]
integ=np.r_[np.zeros(n),np.ones(len(unstable))]
rows=[];rr=[]
for i in range(m):
    row=np.zeros(nall);row[:n]=P[i];row[12+i]-=1
    rows.append(row);rr.append(-b[i])
    if U[i]<=0: continue
    if L[i]>=0:
        rows.append(-row);rr.append(b[i])
        continue
    row=np.zeros(nall);row[12+i]=1;row[binary[i]]=-U[i]
    rows.append(row);rr.append(0.)
    # h - p - L*delta <= -L  (p includes its constant b).
    row=np.zeros(nall);row[:n]=-P[i];row[12+i]+=1;row[binary[i]]=-L[i]
    rows.append(row);rr.append(b[i]-L[i])
A=np.asarray(rows);rhs=np.asarray(rr)
c=np.r_[-obj,np.zeros(len(unstable))]
start=time.time()
r=milp(c,integrality=integ,bounds=Bounds(lb,ub),
       constraints=LinearConstraint(csr_matrix(A),-np.inf,rhs),
       options={"time_limit":240.0,"mip_rel_gap":1e-11})
print("Elapsed",time.time()-start)
print(r)
if r.x is not None:
    print("maximum from MILP",float(R["const"])-r.fun)
    print("box witness",repr(r.x[:12]))
    print("largest constraint violation",np.max(A@r.x-rhs))
    print("integrality violation",np.max(np.abs(r.x[n:]-np.rint(r.x[n:]))))
    np.savez("/work/milp_solution.npz",solution=r.x,maximum=[float(R["const"])-r.fun],
             dual_bound=[float(R["const"])-r.mip_dual_bound],binary_ids=unstable)
with open("/work/milp_model.pkl","wb") as f:
    pickle.dump(dict(c=c,lb=lb,ub=ub,integrality=integ,A=A,
                     rhs=rhs,const=float(R["const"]),binary=binary),f)
