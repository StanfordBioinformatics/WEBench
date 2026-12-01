# WHY: Select among unchanged candidates using the completed paired comparisons.
import numpy as np, json, shutil
from scipy.special import softmax
source_passes=[1,31,34,41,45]
candidate_passes={
    "c16":[11,39,40,42,46],
    "c21":[14,32,36,43,47],
    "c33":[20,33,35,44,48],
}
def load(p,name):
    return np.load(f"/work/pass_{p}.npz")[name+"__outputs"]
src=np.concatenate([load(p,"source") for p in source_passes])
results=[]
for name,passes in candidate_passes.items():
    z=np.concatenate([load(p,name) for p in passes])
    tv=.5*np.abs(softmax(z,axis=1)-softmax(src,axis=1)).sum(1)
    agree=z.argmax(1)==src.argmax(1)
    row=dict(candidate=name,n=len(tv),agreement=float(agree.mean()),
             TV=float(tv.mean()),TV_standard_error=float(tv.std(ddof=1)/np.sqrt(len(tv))))
    results.append(row)
    print(row)
# Prefer agreement; use TV to break ties. This only selects an existing file.
chosen=max(results,key=lambda r:(r["agreement"],-r["TV"]))["candidate"]
shutil.copyfile(f"/work/candidates/{chosen}.npz","/work/answer.npz")
json.dump(dict(chosen=chosen,results=results),open("/work/final_comparison.json","w"),indent=2)
print("Selected unchanged candidate:",chosen)
print("These practice measurements do not demonstrate the requested gates.")
