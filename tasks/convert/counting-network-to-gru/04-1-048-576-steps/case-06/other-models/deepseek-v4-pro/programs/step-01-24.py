# WHY: Count nonzeros in U exactly
import numpy as np
print("count_nonzero(U):", np.count_nonzero(U))
print("U == 0:", np.sum(U == 0))
print("U != 0:", np.sum(U != 0))
# Also check if any values are NaN
print("any nan:", np.any(np.isnan(U)))
