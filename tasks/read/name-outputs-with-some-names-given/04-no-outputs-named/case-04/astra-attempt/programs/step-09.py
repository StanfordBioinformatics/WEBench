# WHY: Compare permutations using only the already-defined weight/trait geometry.
import numpy as np, itertools
from scipy.optimize import quadratic_assignment
D=np.load("/work/trait_geometry.npz")
H=D["unit_affinity"]; B=D["breed_affinity"]; p0=D["heuristic"]
def score(p): return float(np.sum(H*B[p][:,p]))
print("Initial heuristic",p0,score(p0))
for i,j in [(2,8),(9,11),(0,6),(1,7),(3,9),(3,11),(4,9),(5,8)]:
    p=p0.copy();p[i],p[j]=p[j],p[i]
    print("swap",i,j,"score",round(score(p),3))
fixed=np.array([0,1,4,5,6,7])
free=np.array([u for u in range(12) if u not in fixed])
sol=[]
for q in itertools.permutations(p0[free]):
    p=p0.copy();p[free]=q
    sol.append((score(p),p))
print("Top permutations retaining six provisional interpretations:")
for s,p in sorted(sol,key=lambda x:-x[0])[:10]: print(round(s,3),p)
rng=np.random.default_rng(917)
results={}
for anchors in [[1,7],[0,1,6,7]]:
    match=np.array([[u,p0[u]] for u in anchors])
    ss={}
    for i in range(150):
        r=quadratic_assignment(H,B,method="faq",
            options={"maximize":True,"rng":rng,"P0":"randomized","partial_match":match})
        r=quadratic_assignment(H,B,method="2opt",
            options={"maximize":True,"rng":rng,"partial_match":match,
                     "partial_guess":np.column_stack([np.arange(12),r.col_ind])})
        p=r.col_ind;ss[tuple(p)]=score(p)
    print("Provisional fixed units",anchors)
    for p,s in sorted(ss.items(),key=lambda x:-x[1])[:8]: print(round(s,3),p)
    results[str(anchors)]=np.array(list(ss))
np.savez("/work/geometry_alternatives.npz",**results,
         six_fixed_permutations=np.array([p for s,p in sol]),
         six_fixed_scores=np.array([s for s,p in sol]))
