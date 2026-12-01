# WHY: Exact-domain MILP optimization of the symbolically equivalent network.
import numpy as np, pickle, time, warnings
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import csr_matrix
S=pickle.load(open("/work/symbolic.pkl","rb"))
P=pickle.load(open("/work/lp_bounds.pkl","rb"))
ids,idx,tight=P["ids"],P["idx"],P["tight"]
unstable=[j for j in ids[12:] if tight[j][0]<0<tight[j][1]]
n=len(ids); N=n+len(unstable)
binidx={j:n+i for i,j in enumerate(unstable)}
lo=np.array([v[0] for v in P["vb"]]+[0.]*len(unstable))
hi=np.array([v[1] for v in P["vb"]]+[1.]*len(unstable))
integrality=np.zeros(N,dtype=int);integrality[n:]=1
rows=[];lower=[];upper=[]
def constraint(row,l=-np.inf,u=np.inf):
    rows.append(row);lower.append(l);upper.append(u)
for j in ids[12:]:
    e=S["nodes"][j]["expr"]
    c=np.zeros(N)
    for t,v in e.items():
        if t:c[idx[t]]=float(v)
    b=float(e.get(0,0));l,u=tight[j]
    r=-c;r[idx[j]]+=1
    if u<=0:
        lo[idx[j]]=hi[idx[j]]=0
    elif l>=0:
        constraint(r,b,b)
    else:
        constraint(r,l=b)
        q=np.zeros(N);q[idx[j]]=1;q[binidx[j]]=-u
        constraint(q,u=0)
        q=r.copy();q[binidx[j]]=-l
        constraint(q,u=b-l)
obj=np.r_[-P["c"],np.zeros(len(unstable))]
A=csr_matrix(np.array(rows))
model={"obj":obj,"lo":lo,"hi":hi,"integrality":integrality,
       "A":A,"lower":np.array(lower),"upper":np.array(upper),
       "unstable":unstable,"binidx":binidx}
pickle.dump(model,open("/work/milp_model.pkl","wb"))
t=time.time()
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    res=milp(obj,integrality=integrality,bounds=Bounds(lo,hi),
             constraints=LinearConstraint(A,lower,upper),
             options={"time_limit":180.,"mip_rel_gap":0.,
                      "mip_abs_gap":1e-9,"mip_feasibility_tolerance":1e-9,
                      "threads":2,"disp":False})
print("Elapsed",time.time()-t)
print(res.message)
print("nodes",res.get("mip_node_count"),"gap",res.get("mip_gap"))
print("maximum incumbent",None if res.fun is None else -res.fun+P["const"])
print("upper bound",None if res.get("mip_dual_bound") is None else -res.mip_dual_bound+P["const"])
if res.x is not None:
    print("witness",res.x[:12])
pickle.dump(res,open("/work/milp_result.pkl","wb"))
