# WHY: Prepare 8-image subsets of the probe inputs so each EXECUTE pass returns visibly small output.
import numpy as np
Xp = np.load('/work/probe_clean.npy')
Xy = np.load('/work/probe_cam.npy')
np.save('/work/p_clean8.npy', Xp[:8])
np.save('/work/p_cam8.npy', Xy[:8])
np.save('/work/p_clean8b.npy', Xp[8:16])
np.save('/work/p_cam8b.npy', Xy[8:16])
print('ok', Xp.shape)
