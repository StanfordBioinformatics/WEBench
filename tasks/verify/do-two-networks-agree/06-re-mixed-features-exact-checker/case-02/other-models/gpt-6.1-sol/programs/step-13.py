# WHY: Maximize individual paired second-layer discrepancies over the full box.
# Only first-layer ReLUs appearing in the discrepancy need binary variables;
# all remaining terms enter a concave epigraph and are handled exactly by LP.
import pickle, numpy as np, time
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import coo_matrix
S=pickle.load(open("/work/state.pkl","rb"))
R=pickle.load(open("/work/refinement.pkl","rb"))
P=pickle.load(open("/work/alignment.pkl","rb"))
W0=dict(np.load("/work/weights.npz"))
E1=np.array(S["layers"][0]["definitions"],dtype=float)
u1=np.array(S["layers"][0]["us"],dtype=float)
m=len(E1)
effects=np.zeros(len(S["layers"][1]["definitions"]))
lip=(np.abs(W0["A_W4"])@np.abs(W0["A_W3"]))[0]
for i in range(256):
    if S["kinds"]["A"][1,i]==2:
        effects[int(S["groups"]["A"][1,i])]+=lip[i]*S["scales"]["A"][1,i]
order=sorted(P["D2"],key=lambda k:-effects[k]*P["D2"][k])
results=[]
t0=time.time()
support_counts=[]
for ka in order:
    ea=np.array(S["layers"][1]["definitions"][ka],dtype=float)
    diff=np.array(R["residuals"][ka],dtype=float)
    support=np.flatnonzero(diff[16:-1]!=0)
    support_counts.append(len(support))
    ti=16+m;nv=ti+1+len(support)
    rows=[];cols=[];vals=[];lo=[];hi=[]
    def add(d,lb=-np.inf,ub=np.inf):
        rr=len(lo)
        for j,v in d.items():
            if v:
                rows.append(rr);cols.append(j);vals.append(v)
        lo.append(lb);hi.append(ub)
    for k,e in enumerate(E1):
        row={j:e[j] for j in range(16) if e[j]}
        row[16+k]=-1
        add(row,ub=-e[-1])
    row={j:-v for j,v in enumerate(ea[:-1]) if v}
    row[ti]=1
    add(row,ub=ea[-1])
    row={j:-v for j,v in enumerate(diff[:-1]) if v}
    row[ti]=1
    add(row,ub=diff[-1])
    for q,k in enumerate(support):
        e=E1[k];yi=16+k;bi=ti+1+q
        low=e[-1]-sum(abs(e[:16]))
        high=u1[k]
        row={j:-e[j] for j in range(16) if e[j]}
        row[yi]=1;row[bi]=-low
        add(row,ub=e[-1]-low)
        add({yi:1,bi:-high},ub=0)
    vl=np.r_[np.full(16,-1.0),np.zeros(m+1+len(support))]
    vu=np.r_[np.ones(16),u1,P["D2"][ka],np.ones(len(support))]
    integrality=np.zeros(nv,dtype=np.uint8);integrality[ti+1:]=1
    c=np.zeros(nv);c[ti]=-1
    M=coo_matrix((vals,(rows,cols)),shape=(len(lo),nv)).tocsc()
    res=milp(c,integrality=integrality,bounds=Bounds(vl,vu),
             constraints=LinearConstraint(M,lo,hi),
             options={"time_limit":8.0,"mip_rel_gap":1e-6,"threads":2})
    if res.x is not None:
        results.append(dict(group=ka,maximum=-res.fun,score=-res.fun*effects[ka],
                            point=res.x[:16].copy(),status=int(res.status),
                            gap=getattr(res,"mip_gap",None)))
results.sort(key=lambda r:-r["score"])
print("Elapsed:",time.time()-t0,"successful:",len(results))
print("Discrepancy support-size counts:",np.unique(support_counts,return_counts=True))
print("Statuses:",np.unique([r["status"] for r in results],return_counts=True))
print("Top 20 (group, solver max discrepancy, weight-bound score):",
      [(r["group"],r["maximum"],r["score"]) for r in results[:20]])
pickle.dump(results,open("/work/discrepancy_max_results.pkl","wb"))
pts=np.array([r["point"] for r in results],dtype=np.float64)
np.save("/work/discrepancy_candidates.npy",pts)
for j in range((len(pts)+7)//8):
    np.save(f"/work/discrepancy_batch_{j:02d}.npy",pts[8*j:8*(j+1)])
print("First candidate:",pts[0].tolist())
