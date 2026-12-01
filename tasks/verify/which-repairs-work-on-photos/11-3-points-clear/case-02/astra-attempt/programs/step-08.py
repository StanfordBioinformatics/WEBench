# WHY: Check whether the output delta itself is a scaled float32 difference, using weights only.
import numpy as np
Z=np.load("/work/head_analysis.npz")
A1,A2,D1,D2=[Z[k] for k in ("A1","A2","D1","D2")]
def err(a):
    e=a-a.astype(np.float32).astype(np.float64)
    return np.linalg.norm(e)/np.linalg.norm(a),np.max(np.abs(e))
for j in [0,1,4,6,7,9]:
    scores=[]
    for s in np.arange(.1,3.0001,.001):
        e=err(D2[j]/s)
        scores.append((e[0],s,e[1]))
    print("candidate",j)
    for e,s,m in sorted(scores)[:6]:
        print("scale",round(s,6),"relative RMS",e,"max",m)
print("D2_1 at special scales")
for s in [.5,.625,.64,.7,.71,.72,.75,.8,1,1.25,1.6]:
    print(s,err(D2[1]/s))
# Compare bias-difference quantization too; bias does not undergo low-rank truncation.
print("D1 and D2 exact range",D2[1].min(),D2[1].max())
