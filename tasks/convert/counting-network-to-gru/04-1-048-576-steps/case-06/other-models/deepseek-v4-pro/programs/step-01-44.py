# WHY: Test W nonzeros
import numpy as np
val = W[2,3]  # from earlier, W[2,3] was nonzero? Actually W[2] had nonzeros at 3 and 41.
print(val)
print(val == 0.0)
print(val != 0.0)
