# WHY: Time the M00 loop with allow_singular=True precisely.
import numpy as np
from scipy.stats import norm, multivariate_normal
import time

data = np.load('/work/opt_data.npz')
a_i = data['a_i']
a_k = data['a_k']
base_rho = data['base_rho']
# Use a typical rho vector (base_rho)
rho = np.clip(base_rho, -0.999999, 0.999999)
t0 = time.time()
M00 = np.empty(len(rho))
for idx in range(len(rho)):
    cov = [[1, rho[idx]], [rho[idx], 1]]
    M00[idx] = multivariate_normal.cdf([a_i[idx], a_k[idx]], mean=[0,0], cov=cov, allow_singular=True)
t1 = time.time()
print("Time for 1128 cdf calls with allow_singular=True:", t1 - t0)
