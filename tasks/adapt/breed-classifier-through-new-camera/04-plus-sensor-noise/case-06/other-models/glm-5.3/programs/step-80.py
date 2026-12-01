# WHY: Split the fresh eval files into 8-image halves.
import numpy as np
xp = np.load('/work/xpF.npy'); xy = np.load('/work/xyF.npy')
np.save('/work/xpF_a.npy', xp[:8]); np.save('/work/xpF_b.npy', xp[8:])
np.save('/work/xyF_a.npy', xy[:8]); np.save('/work/xyF_b.npy', xy[8:])
