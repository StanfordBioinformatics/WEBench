# WHY: Check difference
import numpy as np
val = U[2,2]
print(val)
print(val - 0.0)
print(val == 0.0)
print(val != 0.0)
print(val < 0.0)
print(val > 0.0)
print(np.isnan(val))
print(np.isinf(val))
print(val.tobytes())
print(np.float64(0.0).tobytes())
print(val == np.float64(0.0))
