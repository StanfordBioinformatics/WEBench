# WHY: Compute alpha_i = -be1_i / g1_i and see the distribution of thresholds.
import numpy as np
g1 = W['g1']
be1 = W['be1']
alpha = -be1 / g1
print("alpha min, max, mean:", alpha.min(), alpha.max(), alpha.mean())
print("alpha samples:", alpha[:10])
# Also check be1, g1
print("be1 samples:", be1[:10])
print("g1 samples:", g1[:10])
