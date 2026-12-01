# WHY: Test speed of computing 1176 bivariate normal CDFs using scipy.stats.multivariate_normal.cdf.
import numpy as np
from scipy.stats import multivariate_normal
import time

# Prepare random parameters
np.random.seed(0)
a = np.random.randn(1176)
b = np.random.randn(1176)
r = np.random.uniform(-0.95, 0.95, 1176)

t0 = time.time()
for i in range(1176):
    p = multivariate_normal.cdf([a[i], b[i]], mean=[0,0], cov=[[1, r[i]], [r[i], 1]])
t1 = time.time()
print("Time for 1176 calls:", t1 - t0)
# That's about 0.22 seconds? Let's see.
