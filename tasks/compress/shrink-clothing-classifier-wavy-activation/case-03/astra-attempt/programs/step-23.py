# WHY: Compare already-built candidates using saved EXECUTE outputs only.
# No weights are optimized, adjusted, or regenerated.
import numpy as np, json, hashlib
from scipy.special import softmax
names=[x["name"] for x in json.load(open("/work/candidates.json"))]
source=np.concatenate([np.load(f"/work/pass_{k}.npz")["source__outputs"] for k in (1,2)])
ps=softmax(source,axis=1)
report=[]
for j,name in enumerate(names):
    z=np.concatenate([np.load(f"/work/pass_{k}.npz")[name+"__outputs"] for k in (3+2*j,4+2*j)])
    p=softmax(z,axis=1)
    tv=np.abs(p-ps).sum(axis=1)/2
    agr=z.argmax(axis=1)==source.argmax(axis=1)
    report.append({"name":name,"agreement":float(agr.mean()),"tv":float(tv.mean()),
                   "tv_se":float(tv.std(ddof=1)/np.sqrt(len(tv)))})
    print(name, "agreement",agr.mean(),"mean TV",tv.mean(),
          "TV SE",tv.std(ddof=1)/np.sqrt(len(tv)),
          "disagreements",np.flatnonzero(~agr).tolist())
    print("sha256",hashlib.sha256(open("/work/"+name+".npz","rb").read()).hexdigest())
    np.savez("/work/initial_"+name+".npz",outputs=z,tv=tv,agreement=agr)
order=sorted(report,key=lambda x:x["tv"])
print("Lowest initial mean TVs:",[(r["name"],r["tv"]) for r in order])
json.dump(report,open("/work/initial_comparison.json","w"),indent=2)
np.save("/work/source_initial.npy",source)
