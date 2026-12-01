# WHY: Re-verify the EXECUTE output comparison in small, robust steps.
import numpy as np
out = np.load('/work/execute_1_outputs.npy', allow_pickle=True)
src = np.stack([np.asarray(o[0][0]).ravel() for o in out])
c1  = np.stack([np.asarray(o[1][0]).ravel() for o in out])
c2  = np.stack([np.asarray(o[2][0]).ravel() for o in out])
pairs = [(0,3),(6,8),(2,5),(11,17),(13,16),(15,19),(12,14),(7,18),(9,10),(1,4)]
sums = np.stack([src[:,a]+src[:,b] for a,b in pairs], axis=1)
maxs = np.stack([np.maximum(src[:,a],src[:,b]) for a,b in pairs], axis=1)
print("A", np.round(np.max(np.abs(c1-sums),axis=0),4).tolist()); print(flush=True)
print("B", np.round(np.max(np.abs(c2-maxs),axis=0),4).tolist()); print(flush=True)
