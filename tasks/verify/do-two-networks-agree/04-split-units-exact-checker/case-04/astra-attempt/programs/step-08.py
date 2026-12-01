# WHY: Prepare weight-derived LP witnesses for the permitted EXECUTE comparison.
import numpy as np, pickle
with open("/work/concave_lp.pkl","rb") as f: rs=pickle.load(f)
eligible=[r for r in rs if r["peak"]>0]
unique={}
for r in eligible:
    unique.setdefault(tuple(np.round(r["x"],8)),r)
cand=list(unique.values())
print("Distinct LP witness locations:",len(cand))
selected=[max(cand,key=lambda r:r["peak"])]
while len(selected)<min(8,len(cand)):
    remaining=[r for r in cand if all(r is not t for t in selected)]
    selected.append(max(remaining,key=lambda r:min(np.linalg.norm(r["x"]-t["x"]) for t in selected)))
xs=np.array([r["x"] for r in selected],dtype=np.float64)
np.save("/work/lp_witnesses.npy",xs)
print("Selected groups",[r["k"] for r in selected])
print("Witnesses",xs.tolist())
