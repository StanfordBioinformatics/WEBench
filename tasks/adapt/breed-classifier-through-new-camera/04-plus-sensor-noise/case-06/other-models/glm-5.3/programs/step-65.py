# WHY: Concatenate mixed-eval camera images 16-31 into one file for a single-pass check.
import numpy as np
a = np.load('/work/xyM_2.npy'); b = np.load('/work/xyM_3.npy')
np.save('/work/xyM_23.npy', np.concatenate([a,b],0))
print(np.concatenate([a,b],0).shape)
