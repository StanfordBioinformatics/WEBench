# WHY: Solve global box LPs for concave layer-2 expressions; these are bounds and LP witnesses, not forward evaluations.
import numpy as np, pickle, collections, time
from scipy.optimize import linprog
S=pickle.load(open("/work/symbolic_state.pkl","rb"))
h1,h2=S["history"][:2]
E1=np.array([g["e"] for g in h1["groups"]],dtype=float)
m=len(E1)
# Variables: x[16], t[m], with t >= 0 and t >= each first-layer affine form.
Aub=np.hstack([E1[:,1:],-np.eye(m)])
bub=-E1[:,0]
bounds=[(-1,1)]*16+[(0,None)]*m
members=collections.defaultdict(list)
for n in ["A","B"]:
    for i in range(256):
        if S["cert"][n]["kind"][1,i]==2:
            members[int(S["cert"][n]["group"][1,i])].append((n,i))
stats=collections.Counter()
results=[]
t0=time.time()
for k,g in enumerate(h2["groups"]):
    e=np.array(g["e"],dtype=float)
    if np.all(e[17:]<=0):
        stats["concave"]+=1
        c=-np.r_[e[1:17],e[17:]]
        # Rescaling keeps the LP coefficients moderate.
        norm=max(1,np.max(np.abs(c)))
        r=linprog(c/norm,A_ub=Aub,b_ub=bub,bounds=bounds,method="highs")
        assert r.success,r.message
        mx=e[0]-r.fun*norm
        results.append({"group":k,"maximum":mx,"x":r.x[:16],
                        "members":members[k],"expression":tuple(g["e"])})
        stats["concave_max_positive" if mx>1e-7 else "concave_max_nonpositive"]+=1
    else: stats["nonconcave"]+=1
print("LP stats",stats,"seconds",time.time()-t0)
for r in sorted(results,key=lambda r:r["maximum"],reverse=True)[:25]:
    print("group",r["group"],"max primitive preactivation",r["maximum"],"members",r["members"])
print("max quantiles",np.quantile([r["maximum"] for r in results],[0,.1,.5,.9,1]))
pickle.dump(results,open("/work/concave_lps.pkl","wb"))
# Fix a batch of diagnostic candidates using only LP-derived bounds.
ordered=sorted(results,key=lambda r:r["maximum"],reverse=True)
cand=np.array([r["x"] for r in ordered[:8]])
np.save("/work/lp_candidates.npy",np.clip(cand,-1,1))
print("Saved 8 LP-derived candidate inputs.")
