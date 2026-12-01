# WHY: Optimize concave symbolic pre-activations by LP over the entire input box; use solver-returned bounds and witnesses only.
import numpy as np,pickle,time
from scipy.optimize import linprog
from scipy import sparse
C=np.load("/work/answer.npz")
with open("/work/symbolic.pkl","rb") as f:S=pickle.load(f)
I1,I2=S["info"][:2]
E=np.array(I1["defs"],dtype=float)
m=len(E)
Aub=sparse.hstack([sparse.csr_matrix(E[:,1:17]),-sparse.eye(m)],format="csr")
bub=-E[:,0]
box=[(-1,1)]*16+[(0,None)]*m
results={}
t0=time.time()
for n,p in [("A","a"),("B","b")]:
    seen=set(); rr=[]
    for i in range(256):
        if C[p+"_kind"][1,i]!=2:continue
        g=int(C[p+"_group"][1,i])
        if g in seen:continue
        seen.add(g)
        z=np.array(I2["Z"][n][i],dtype=float)/2**I2["shift"]
        if np.any(z[1:17]) or not np.all(z[17:]<0):continue
        normalization=float(np.max(-z[17:]))
        q=z/normalization
        res=linprog(np.r_[np.zeros(16),-q[17:]],A_ub=Aub,b_ub=bub,
                    bounds=box,method="highs")
        if not res.success:raise RuntimeError(res.message)
        rr.append(dict(unit=i,group=g,normalization=normalization,
                       maximum=q[0]-res.fun,point=res.x[:16].copy()))
    results[n]=rr
    vals=np.array([v["maximum"] for v in rr])
    print(n,"concave groups",len(rr),"maximum quantiles",np.quantile(vals,[0,.1,.5,.9,1]),
          "positive",sum(vals>1e-8),flush=True)
align=np.load("/work/layer2_align.npz")["matches"]
b_by_group={r["group"]:r for r in results["B"]}
match_groups={int(m[1]):int(m[2]) for m in align}
rank=[]
for ra in results["A"]:
    gb=match_groups.get(ra["group"],ra["group"])
    rb=b_by_group[gb]
    rank.append((ra["maximum"]-rb["maximum"],ra["maximum"],rb["maximum"],
                 ra["group"],gb,ra["unit"],rb["unit"]))
rank.sort(reverse=True)
print("Largest normalized differences of maxima",rank[:20])
print("Largest A maxima",sorted([(r["maximum"],r["group"],r["unit"]) for r in results["A"]],reverse=True)[:12])
with open("/work/peak_lps.pkl","wb") as f:pickle.dump(dict(results=results,rank=rank),f)
# These eight candidates are selected solely by global LP optima, not by network evaluations.
a_by_group={r["group"]:r for r in results["A"]}
pts=np.array([a_by_group[v[3]]["point"] for v in rank[:8]])
np.save("/work/lp_peak_candidates.npy",pts)
print("Saved eight LP witnesses; elapsed",time.time()-t0)
