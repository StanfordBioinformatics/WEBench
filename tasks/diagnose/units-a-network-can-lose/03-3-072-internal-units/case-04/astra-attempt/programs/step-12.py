# WHY: Extend the exact symbolic exclusion certificates across more full activation regions.
import sys,time,numpy as np
sys.path.insert(0,"/work")
import region_analysis as ra
t=time.time()
for n in range(1,5):
    reg=ra.make_region(202600+n)
    state=ra.analyze_region(reg,n)
print("batch seconds",time.time()-t)
print("first units not yet covered by a facet certificate",np.flatnonzero(~state["mixed_ruled"]).tolist())
print("unruled second-layer units",np.flatnonzero(~state["second_ruled"]).tolist())
