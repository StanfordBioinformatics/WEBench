# WHY: Characterize the inverse problem from the supplied tensors.
import numpy as np
for k in W:
    a = W[k]
    if k.startswith("cam_"):
        print(k, a)
    else:
        print(k, a.shape, "min max rms", a.min(), a.max(), np.mean(a*a)**0.5)
