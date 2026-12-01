# WHY: Solve an exact ReLU MILP over the full input box, using valid domain-wide big-M bounds.
import numpy as np, pickle, time, warnings
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import csc_matrix
with open("/work/reduced.pkl","rb") as f: S=pickle.load(f)
with open("/work/lp_bounds.pkl","rb") as f: B=pickle.load(f)
ids,idx=B["ids"],B["idx"]
mixed=[v for v in sorted(S["needed"]) if B["prebounds"][v][0]<0<B["prebounds"][v][1]]
n0=len(ids); n=n0+len(mixed)
di={v:n0+j for j,v in enumerate(mixed)}
lower=np.array([p[0] for p in B["bounds"]]+[0.]*len(mixed))
upper=np.array([p[1] for p in B["bounds"]]+[1.]*len(mixed))
integ=np.zeros(n); integ[n0:]=1
rows=[]; lbs=[]; ubs=[]
def rowadd(a,l,u):
    rows.append(a); lbs.append(l); ubs.append(u)
for v in sorted(S["needed"]):
    a=S["defs"][v]; c=np.zeros(n); const=float(a.get(0,0))
    for w,q in a.items():
        if w: c[idx[w]]=float(q)
    h=np.zeros(n); h[idx[v]]=1
    l,u=B["prebounds"][v]
    if u<=0:
        rowadd(c,-np.inf,-const)
    elif l>=0:
        rowadd(h-c,const,const)
    else:
        rowadd(c-h,-np.inf,-const)
        r=h.copy(); r[di[v]]=-u
        rowadd(r,-np.inf,0.)
        r=h-c; r[di[v]]=-l
        rowadd(r,-np.inf,const-l)
obj=np.zeros(n); obj[:n0]=-B["obj"]
cons=LinearConstraint(csc_matrix(np.array(rows)),np.array(lbs),np.array(ubs))
opts={"time_limit":180., "mip_rel_gap":0., "presolve":True,
      "mip_feasibility_tolerance":1e-9,
      "primal_feasibility_tolerance":1e-9, "dual_feasibility_tolerance":1e-9}
t=time.time()
r=milp(obj,integrality=integ,bounds=Bounds(lower,upper),constraints=cons,options=opts)
print("Elapsed:",time.time()-t)
print("Status:",r.status,r.message)
print("MIP node count:",getattr(r,"mip_node_count",None),"gap:",getattr(r,"mip_gap",None))
offset=float(S["out"].get(0,0))
print("Maximum lower bound:",None if r.fun is None else offset-r.fun)
print("Maximum upper bound:",offset-getattr(r,"mip_dual_bound",np.nan))
if r.x is not None:
    print("Maximiser:",repr(r.x[:12]))
    np.savez("/work/milp_witness.npz", maximiser=r.x[:12], maximum=np.array([offset-r.fun]),
             all_variables=r.x)
with open("/work/milp_model.pkl","wb") as f:
    pickle.dump(dict(obj=obj,lower=lower,upper=upper,integ=integ,
                     A=np.array(rows),lbs=np.array(lbs),ubs=np.array(ubs),
                     di=di,offset=offset,result=r),f)
