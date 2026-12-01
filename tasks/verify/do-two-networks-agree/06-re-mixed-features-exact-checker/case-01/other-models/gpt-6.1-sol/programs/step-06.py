# WHY: Match symbolic second-layer expressions by their coefficients to expose structural differences, not fit network behavior.
import numpy as np, pickle, collections
from scipy.optimize import linear_sum_assignment
C=np.load("/work/answer.npz")
with open("/work/symbolic.pkl","rb") as f: S=pickle.load(f)
info=S["info"][1]
reps={}
for n,p in [("A","a"),("B","b")]:
    reps[n]={}
    for i in range(256):
        if C[p+"_kind"][1,i]==2:
            reps[n].setdefault(int(C[p+"_group"][1,i]),i)
    print(n,"groups",len(reps[n]))
shared=set(reps["A"]) & set(reps["B"])
private={n:sorted(set(reps[n])-shared) for n in "AB"}
rows={n:np.array([info["Z"][n][reps[n][g]] for g in private[n]],dtype=float) for n in "AB"}
norm={n:np.linalg.norm(rows[n],axis=1) for n in "AB"}
unit={n:rows[n]/norm[n][:,None] for n in "AB"}
dist=np.sqrt(np.maximum(0,2-2*unit["A"]@unit["B"].T))
ia,ib=linear_sum_assignment(dist)
matches=[]
for ai,bi in zip(ia,ib):
    ga,gb=private["A"][ai],private["B"][bi]
    a=rows["A"][ai]; b=rows["B"][bi]
    # Identify a power-of-two rescaling directly from symbolic coefficient norms.
    ratio=norm["B"][bi]/norm["A"][ai]
    p2=2.**round(np.log2(ratio))
    delta=b/p2-a
    nz=np.flatnonzero(delta)
    matches.append((float(dist[ai,bi]),ga,gb,reps["A"][ga],reps["B"][gb],p2,
                    [(int(j),float(delta[j]/2**info["shift"])) for j in nz]))
print("Counts",len(private["A"]),len(private["B"]))
print("Matched distance quantiles",np.quantile([v[0] for v in matches],[0,.1,.5,.9,1]))
print("Difference supports",collections.Counter(len(v[-1]) for v in matches))
for m in sorted(matches)[:6]+sorted(matches)[-6:]:
    print("MATCH",m[:6],"delta",m[-1][:30])
np.savez("/work/layer2_align.npz",matches=np.array([m[:6] for m in matches]))
