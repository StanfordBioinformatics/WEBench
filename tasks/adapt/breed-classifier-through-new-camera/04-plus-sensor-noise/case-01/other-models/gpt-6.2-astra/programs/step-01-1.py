# WHY: Read the specified camera and weight tensors to characterize the inverse problem.
import numpy as np
for k in W:
    a = W[k]
    if k.startswith("cam_"):
        print(k, a)
    else:
        print(k, a.shape, "min max rms", a.min(), a.max(), np.mean(a*a)**0.5)
