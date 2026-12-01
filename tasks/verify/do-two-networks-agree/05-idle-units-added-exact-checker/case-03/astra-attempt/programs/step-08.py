# WHY: Solve full-box LPs for the maxima of concave layer-2 pre-activations.
# The epigraph formulation is exact because all first-layer coefficients
# in these objectives are negative. Only solver witnesses and optima are used.
import numpy as np, pickle, collections, time
from scipy.optimize import linprog
R=pickle.load(open("/work/symbolic.pkl","rb"))
h1,h2=R["history"][:2]
reps=np.array(h1["reps"],dtype=float)
ng=len(reps)
# g_j >= e_j(x), with x in [-1,1]^16 and g_j >= 0.
Aub=np.hstack([reps[:,1:],-np.eye(ng)])
bub=-reps[:,0]
bounds=[(-1.,1.)]*16+[(0.,float(u)) for u in h1["group_upper"]]
members=collections.defaultdict(set)
for n in "AB":
    for kind,g,s in h2["unitdata"][n]:
        if kind==2: members[g].add(n)
candidates=[]
t=time.time()
for n in "AB":
    seen=set()
    for i,(kind,g,s) in enumerate(h2["unitdata"][n]):
        if kind!=2 or len(members[g])==2 or g in seen: continue
        seen.add(g)
        z=np.asarray(h2["Z"][n][i],dtype=float)/h2["den"]
        if not (np.all(z[17:]<=0) and np.any(z[17:]<0)): continue
        normalizer=abs(z[0]) if z[0] else np.max(np.abs(z))
        c=-np.r_[z[1:17],z[17:]]/normalizer
        res=linprog(c,A_ub=Aub,b_ub=bub,bounds=bounds,method="highs")
        assert res.success,res.message
        max_normalized=z[0]/normalizer-res.fun
        candidates.append(dict(network=n,unit=i,group=g,
                               max_normalized=float(max_normalized),
                               max_pre=float(max_normalized*normalizer),
                               x=res.x[:16].copy()))
print("LPs solved:",len(candidates),"seconds",time.time()-t)
print("maximum preactivation / bias quantiles:",
      np.quantile([v["max_normalized"] for v in candidates],[0,.1,.5,.9,1]))
candidates.sort(key=lambda v:v["max_normalized"],reverse=True)
for v in candidates[:16]:
    print({k:v[k] for k in ["network","unit","group","max_normalized","max_pre"]})
# Choose eight distinct LP witnesses by their LP margins, before any EXECUTE.
selected=[]
for v in candidates:
    if all(np.max(np.abs(v["x"]-w["x"]))>1e-6 for w in selected):
        selected.append(v)
    if len(selected)==8: break
pickle.dump(candidates,open("/work/lp_candidates.pkl","wb"))
pickle.dump(selected,open("/work/selected_candidates.pkl","wb"))
np.save("/work/lp_points.npy",np.array([v["x"] for v in selected],dtype=np.float64))
print("Eight selected LP witnesses saved to /work/lp_points.npy")
