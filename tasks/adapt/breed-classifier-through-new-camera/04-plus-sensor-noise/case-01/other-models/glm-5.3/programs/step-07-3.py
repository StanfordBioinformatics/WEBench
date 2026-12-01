# WHY: Save the remaining 20 clean probe images for one EXECUTE pass.
import numpy as np
Xp = np.load('/work/probe_clean.npy')
np.save('/work/p_clean20.npy', Xp[4:24])
print(Xp[4:24].shape)
