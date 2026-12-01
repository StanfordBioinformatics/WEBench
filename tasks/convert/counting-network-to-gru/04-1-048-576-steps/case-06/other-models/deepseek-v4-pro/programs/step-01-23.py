# WHY: Check if -0.0 is nonzero in numpy
import numpy as np
a = np.array([-0.0, 0.0, 1.0])
print(np.nonzero(a))
