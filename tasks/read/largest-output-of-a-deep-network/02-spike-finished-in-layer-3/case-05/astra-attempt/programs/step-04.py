# WHY: Bound and globally optimize the exact reduced ReLU graph over the entire box
# using LP relaxations and a MILP; no network is evaluated at a chosen input.
import numpy as np, pickle, time
from scipy.optimize import linprog, milp, Bounds, LinearConstraint
from scipy.sparse import csr_matrix

S=pickle.load(open("/work/symbolic.pkl","rb"))
ids=sorted(S["needed"]); m=len(ids); n=12+m
pos={j:12+i for i,j in enumerate(ids)}
P=np.zeros((m,n)); b=np.zeros(m)
for i,j in enumerate(ids):
    for k,v in S["defs"][j]["affine"].items():
        if k==-1: b[i]=float(v)
        else: P[i,k if k<12 else pos[k]]=float(v)
obj=np.zeros(n); const=0.
for k,v in S["output"].items():
    if k==-1: const=float(v)
    else: obj[k if k<12 else pos[k]]=float(v)

# Sequential domain-wide LP bounds, using the ReLU convex hulls of earlier nodes.
L=[]; U=[]
A=[]; rhs=[]
vl=np.r_[-np.ones(12),np.zeros(m)]
vu=np.r_[np.ones(12),np.full(m,np.inf)]
for i,j in enumerate(ids):
    bounds=list(zip(vl,vu))
    mn=linprog(P[i],A_ub=np.asarray(A) if A else None,
               b_ub=np.asarray(rhs) if A else None,bounds=bounds,method="highs")
    mx=linprog(-P[i],A_ub=np.asarray(A) if A else None,
               b_ub=np.asarray(rhs) if A else None,bounds=bounds,method="highs")
    assert mn.success and mx.success,(mn.message,mx.message)
    lo=mn.fun+b[i]; hi=-mx.fun+b[i]
    pad=1e-9*max(1,abs(lo),abs(hi))
    lo-=pad;hi+=pad
    L.append(lo);U.append(hi);vu[12+i]=max(0,hi)
    # h >= p
    row=P[i].copy(); row[12+i]-=1
    A.append(row);rhs.append(-b[i])
    if hi<=0:
        vu[12+i]=0
    elif lo>=0:
        row=-P[i].copy();row[12+i]+=1
        A.append(row);rhs.append(b[i])
    else:
        slope=hi/(hi-lo)
        row=-slope*P[i]; row[12+i]+=1
        A.append(row);rhs.append(slope*(b[i]-lo))
    print("symbol",j,"preactivation bounds",lo,hi)
L=np.asarray(L);U=np.asarray(U)
np.savez("/work/reduced.npz",ids=ids,P=P,b=b,obj=obj,const=const,L=L,U=U)

# Full exact disjunction for every unstable ReLU.
unstable=[i for i in range(m) if L[i]<0<U[i]]
nall=n+len(unstable)
binary={i:n+t for t,i in enumerate(unstable)}
lb=np.r_[vl,np.zeros(len(unstable))]
ub=np.r_[vu,np.ones(len(unstable))]
integ=np.r_[np.zeros(n),np.ones(len(unstable))]
rows=[]; rr=[]
for i in range(m):
    row=np.zeros(nall);row[:n]=P[i];row[12+i]-=1
    rows.append(row);rr.append(-b[i])
    if U[i]<=0:
        continue
    if L[i]>=0:
        rows.append(-row);rr.append(b[i])
        continue
    # h <= U delta
    row=np.zeros(nall);row[12+i]=1;row[binary[i]]=-U[i]
    rows.append(row);rr.append(0.)
    # h <= p - L(1-delta)
    row=np.zeros(nall);row[:n]=-P[i];row[12+i]+=1;row[binary[i]]=L[i]
    rows.append(row);rr.append(b[i]-L[i])
c=np.r_[-obj,np.zeros(len(unstable))]
start=time.time()
r=milp(c,integrality=integ,bounds=Bounds(lb,ub),
       constraints=LinearConstraint(csr_matrix(rows),-np.inf,np.asarray(rr)),
       options={"time_limit":240.0,"mip_rel_gap":1e-10})
print("Elapsed",time.time()-start)
print(r)
if r.x is not None:
    print("maximum from MILP",const-r.fun)
    print("box witness",r.x[:12])
    np.savez("/work/milp_solution.npz",solution=r.x,maximum=[const-r.fun],
             dual_bound=[const-r.mip_dual_bound],binary_ids=unstable)
with open("/work/milp_model.pkl","wb") as f:
    pickle.dump(dict(c=c,lb=lb,ub=ub,integrality=integ,A=np.asarray(rows),
                     rhs=np.asarray(rr),const=const,binary=binary),f)
