# WHY: Prepare the 16-image evaluation input (camera images of probes 0-15) and a second independent
# probe set (different seed) for verification of the selected candidate.
import numpy as np
Xy = np.load('/work/probe_cam.npy')
np.save('/work/eval16.npy', Xy[:16])
print('eval16 saved', Xy[:16].shape)
