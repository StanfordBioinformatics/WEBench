# WHY: Cap is 16 samples per pass, so use 8 points x 2 networks. Split the probe list into two halves.
import numpy as np
pts = np.load('/work/probe1.npy')
np.save('/work/probe1a.npy', pts[:8])
np.save('/work/probe1b.npy', pts[8:])
print(pts[:8].shape, pts[8:].shape)
