# WHY: Inspect supplied weights and specialist changes using weight-only statistics.
import numpy as np
from pathlib import Path
print("keys", list(W.keys()))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, "norm", round(float(np.linalg.norm(a)),6),
          "min/max", round(float(a.min()),6),round(float(a.max()),6))
for layer in ["conv6_w","conv6_b","fc1_w","fc1_b"]:
    x,y,z=[np.asarray(W[p+"_"+layer]) for p in ["base","A","B"]]
    da,db=y-x,z-x
    print("CHANGE",layer, "A",np.linalg.norm(da),"B",np.linalg.norm(db),
          "A-B",np.linalg.norm(y-z),
          "delta cosine",np.sum(da*db)/(np.linalg.norm(da)*np.linalg.norm(db)))
Path("/work").mkdir(exist_ok=True)
