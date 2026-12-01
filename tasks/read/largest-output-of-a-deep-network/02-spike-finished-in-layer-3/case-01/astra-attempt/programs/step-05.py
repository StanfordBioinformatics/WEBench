# WHY: Solve a global MILP representation of the symbolically equivalent network over [-1,1]^12.
import numpy as np, pickle, time
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import csc_matrix
from fractions import Fraction as F

s=pickle.load(open("/work/symbolic.pkl","rb"))
ids=list(range(12))+sorted(s["needed"])
pos={j:i for i,j in enumerate(ids)}
relu_ids=sorted(s["needed"])
ncont=len(ids)
nvar=ncont+len(relu_ids)
lb=np.r_[np.full(12,-1.),np.zeros(nvar-12)]
ub=np.r_[np.ones(12),[float(s["bounds"][j][1]) for j in relu_ids],
         np.ones(len(relu_ids))]
integrality=np.r_[np.zeros(ncont,dtype=int),np.ones(len(relu_ids),dtype=int)]
rows=[]; lows=[]; highs=[]; prebounds={}
for t,j in enumerate(relu_ids):
    expr=s["nodes"][j]
    lo=hi=expr.get(-1,F(0))
    for i,a in expr.items():
        if i==-1: continue
        l,u=s["bounds"][i]
        lo+=a*(l if a>0 else u)
        hi+=a*(u if a>0 else l)
    L,U=float(lo),float(hi)
    prebounds[j]=(L,U)
    base=np.zeros(nvar)
    base[pos[j]]=1
    for i,a in expr.items():
        if i!=-1: base[pos[i]]-=float(a)
    bias=float(expr.get(-1,0))
    rows.append(base.copy()); lows.append(bias); highs.append(np.inf)
    row=base.copy(); row[ncont+t]=-L
    rows.append(row); lows.append(-np.inf); highs.append(bias-L)
    row=np.zeros(nvar); row[pos[j]]=1; row[ncont+t]=-U
    rows.append(row); lows.append(-np.inf); highs.append(0.)
c=np.zeros(nvar)
for j,a in s["out"].items():
    if j!=-1: c[pos[j]]=-float(a)
constant=float(s["out"].get(-1,0))
A=np.array(rows); cl=np.array(lows); cu=np.array(highs)
np.savez("/work/milp_model.npz",c=c,A=A,cl=cl,cu=cu,lb=lb,ub=ub,
         integrality=integrality,constant=constant,ids=np.array(ids))
print("MILP:",nvar,"variables;",len(relu_ids),"binary;",len(rows),"constraints")
print("Preactivation interval bounds:",prebounds)
start=time.time()
res=milp(c,integrality=integrality,bounds=Bounds(lb,ub),
         constraints=LinearConstraint(csc_matrix(A),cl,cu),
         options={"time_limit":180.,"mip_rel_gap":1e-11,"disp":True})
print("Elapsed:",time.time()-start)
print("Status:",res.status,res.message)
print("Objective:",None if res.fun is None else constant-res.fun)
print("MILP dual bound:",getattr(res,"mip_dual_bound",None))
print("Gap:",getattr(res,"mip_gap",None),"nodes:",getattr(res,"mip_node_count",None))
if res.x is not None:
    print("Witness:",res.x[:12])
    np.savez("/work/milp_result.npz",solution=res.x,maximum=constant-res.fun,
             dual_bound=constant-res.mip_dual_bound)
pickle.dump(res,open("/work/milp_result.pkl","wb"))
