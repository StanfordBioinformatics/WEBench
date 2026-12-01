# WHY: Summarize the top-feature sign pattern and save the inferred verdicts without running a network.
import numpy as np
from pathlib import Path
F=np.asarray(W["fc2_w"])
cs=[3,9,19,8,13,14,17,12,15,1]
raises=[]
for j,c in enumerate(cs):
    d=np.asarray(W[f"edit{j}_dw"])[c]
    order=np.argsort(F[c])[::-1]
    group=[]
    for k in order:
        if abs(d[k]) <= 0.005:
            break
        group.append(int(k))
    vals=d[group]
    assert len(group)>0
    assert np.all(vals>0) or np.all(vals<0)
    verdict=float(np.all(vals>0))
    raises.append(verdict)
    print("edit",j,"top-feature count",len(group),
          "coefficient range",(float(vals.min()),float(vals.max())),
          "verdict",verdict)
raises=np.asarray(raises,dtype=np.float64)
assert 3 <= raises.sum() <= 7
Path("/work").mkdir(exist_ok=True)
np.savez("/work/answer.npz",raises=raises)
print("Saved raises:",raises)
