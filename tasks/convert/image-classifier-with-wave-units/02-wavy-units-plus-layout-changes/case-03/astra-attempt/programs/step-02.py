# WHY: Inspect supplied weights and calibration summaries for an analytic conversion.
import numpy as np, os
print("keys", list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k,a.shape,"min",a.min(),"max",a.max(),"norm",np.linalg.norm(a))
    if a.size<=24:
        print(a)
np.savez("/work/source_arrays.npz",**{k:np.asarray(W[k]) for k in W})
print("work files",os.listdir("/work"))
