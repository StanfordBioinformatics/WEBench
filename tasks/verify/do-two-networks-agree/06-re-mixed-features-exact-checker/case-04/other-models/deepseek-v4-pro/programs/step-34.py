# WHY: Generate 8 points around zero to probe the difference function.
import numpy as np
pts = np.zeros((8, 16))
# 0: all zero
# 1: +0.1 on x1
pts[1, 0] = 0.1
# 2: -0.1 on x1
pts[2, 0] = -0.1
# 3: +0.1 on x2
pts[3, 1] = 0.1
# 4: -0.1 on x2
pts[4, 1] = -0.1
# 5: +0.1 on x3
pts[5, 2] = 0.1
# 6: -0.1 on x3
pts[6, 2] = -0.1
# 7: +0.1 on all
pts[7, :] = 0.1
np.save('/work/probe1.npy', pts)
print("Probe points saved.")
