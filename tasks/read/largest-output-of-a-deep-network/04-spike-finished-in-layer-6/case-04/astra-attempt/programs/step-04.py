# WHY: Build and solve a global MILP encoding the remaining ReLUs exactly, not an input-scored search.
import numpy as np, pickle, math, time
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import csr_matrix

D=pickle.load(open("/work/lp_reduced.pkl","rb"))
rel=sorted(D["relevant"]); nodes=D["nodes"]
n=len(D["bounds"]); m=len(rel)
scales=np.ones(n+m)
for j in range(12,n):
    u=float(D["bounds"][j][1])
    scales[j]=2.0**math.ceil(math.log2(u)) if u>0 else 1
rows=[];lower=[];upper=[]
def add(row,lo=-np.inf,up=np.inf):
    v=np.zeros(n+m)
    for j,a in row.items():
        v[j]=float(a)*scales[j]
    rows.append(v);lower.append(lo);upper.append(up)
for row,b in zip(D["A"],D["B"]):
    add(row,up=float(b))
byold={old:(l,u) for old,l,u,s in D["certificates"]}
for t,j in enumerate(rel):
    e=nodes[j];l,u=map(float,byold[D["sourceids"][j]])
    z=n+t
    # q <= e - l(1-z)
    row={i:-float(a) for i,a in e.items() if i>=0}
    row[j]=row.get(j,0)+1
    row[z]=row.get(z,0)-l
    # Normalize by q's maximum scale to retain accuracy at narrow peaks.
    row={i:a/scales[j] for i,a in row.items()}
    add(row,up=(float(e.get(-1,0))-l)/scales[j])
    # q <= u*z
    add({j:1/scales[j],z:-u/scales[j]},up=0)
c=np.zeros(n+m)
for j,a in D["output"].items():
    if j>=0:c[j]=-float(a)*scales[j]
lb=np.array([float(l)/scales[j] for j,(l,u) in enumerate(D["bounds"])]+[0]*m)
ub=np.array([float(u)/scales[j] for j,(l,u) in enumerate(D["bounds"])]+[1]*m)
integrality=np.array([0]*n+[1]*m)
mat=csr_matrix(np.array(rows))
start=time.time()
res=milp(c,integrality=integrality,bounds=Bounds(lb,ub),
         constraints=LinearConstraint(mat,np.array(lower),np.array(upper)),
         options={"time_limit":180,"mip_rel_gap":1e-10,"presolve":True})
print(res.message)
print("MILP objective maximum:",None if res.fun is None else -res.fun+float(D["output"].get(-1,0)))
print("MILP upper bound:",None if getattr(res,"mip_dual_bound",None) is None else -res.mip_dual_bound+float(D["output"].get(-1,0)))
print("Gap:",getattr(res,"mip_gap",None),"Nodes:",getattr(res,"mip_node_count",None))
if res.x is not None: print("Witness:",res.x[:12])
print("Elapsed:",time.time()-start)
pickle.dump(dict(result=res,scales=scales,c=c,lb=lb,ub=ub,integrality=integrality,
                 matrix=mat,lower=np.array(lower),upper=np.array(upper),rel=rel),
            open("/work/milp.pkl","wb"))
