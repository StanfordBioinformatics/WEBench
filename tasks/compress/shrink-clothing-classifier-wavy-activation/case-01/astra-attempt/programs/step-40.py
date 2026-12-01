# WHY: Compare existing candidates using saved EXECUTE logits, without changing or fitting weights.
import numpy as np, json
from scipy.special import softmax
src=np.load("/work/pass_1.npz")["source__outputs"]
ps=softmax(src,axis=1)
rows=[]
for p in range(2,31):
    f=np.load(f"/work/pass_{p}.npz")
    name=f.files[0]
    z=f[name]
    tv=.5*np.abs(ps-softmax(z,axis=1)).sum(1)
    rows.append(dict(candidate=name.split("__")[0],pass_number=p,
                     agreement=float(np.mean(z.argmax(1)==src.argmax(1))),
                     TV=float(tv.mean())))
rows.sort(key=lambda x:x["TV"])
for row in rows:
    print(row)
json.dump(rows,open("/work/comparison_summary.json","w"),indent=2)
