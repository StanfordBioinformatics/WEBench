# WHY: Check bytes of U[2,2]
import numpy as np
val = U[2,2]
print(val)
print(val == 0.0)
print(val.tobytes())
print(np.float64(0.0).tobytes())
