# WHY: Inspect exhaustive LP case feasibility and derive residual second-layer pair exclusions from extrema.
import numpy as np
D=np.load("/work/source_copy.npz"); E=np.load("/work/exact_max2.npz")
for j,m in E["results"]:
    j=int(j); vals=E[str(j)]
    print(j,"finite cases",int(np.isfinite(vals).sum()),"of",len(vals),
          "max",m,"weighted positive maximum",abs(D["W3"][0,j])*max(0,m))
