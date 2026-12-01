# WHY: Print range of parameters for the ReLU layer.
import numpy as np

be1 = W['be1']
g1 = W['g1']
v1 = W['v1']
m1 = W['m1']

sigma_h = np.abs(g1)
a = be1 / sigma_h
print("a (be1/|g1|): min", np.min(a), "max", np.max(a))
print("sigma_h: min", np.min(sigma_h), "max", np.max(sigma_h))
# Check for any sigma_h == 0
print("Number of zero sigma_h:", np.sum(sigma_h == 0))
# If sigma_h == 0, then h is deterministic: h = relu(be1_i) = max(0, be1_i). We can handle separately.
