# WHY: Prepare the three MILP-found points (where unshared layer-2 A units are active) as inputs
# for EXECUTE to measure the actual output difference. This is a measurement only.
import numpy as np
pts=[]
for i in (159,115,170):
    try: pts.append(np.load('/work/x_unit_%d.npy'%i))
    except Exception as e: print('missing',i,e)
pts=np.array(pts)
np.save('/work/milp_inputs.npy',pts)
print(pts.shape); print(pts)
