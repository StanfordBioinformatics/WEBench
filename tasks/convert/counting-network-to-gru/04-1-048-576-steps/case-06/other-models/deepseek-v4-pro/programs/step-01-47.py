# WHY: Copy U and test
import numpy as np
U_copy = np.array(U)
val = U_copy[2,2]
print(val)
print(val == 0.0)
print(val != 0.0)
