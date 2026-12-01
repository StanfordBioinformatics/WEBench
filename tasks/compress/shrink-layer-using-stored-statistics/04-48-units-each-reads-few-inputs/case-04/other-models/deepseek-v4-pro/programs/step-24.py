# WHY: Test if scipy.special.owens_t exists and its speed.
import numpy as np
from scipy.special import owens_t
import time

# Test a single value
print("owens_t(0.5, 0.3) =", owens_t(0.5, 0.3))

# Time for many calls
np.random.seed(0)
h = np.random.randn(1000)
a = np.random.rand(1000)
t0 = time.time()
for i in range(1000):
    owens_t(h[i], a[i])
t1 = time.time()
print("Time for 1000 calls:", t1 - t0)
