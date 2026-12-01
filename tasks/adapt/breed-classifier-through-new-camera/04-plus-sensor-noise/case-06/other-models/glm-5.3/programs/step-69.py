# WHY: Concatenate mixed-eval camera images 0-15 into one file.
import numpy as np
a = np.load('/work/xyM_0.npy'); b = np.load('/work/xyM_1.npy')
np.save('/work/xyM_01.npy', np.concatenate([a,b],0))
