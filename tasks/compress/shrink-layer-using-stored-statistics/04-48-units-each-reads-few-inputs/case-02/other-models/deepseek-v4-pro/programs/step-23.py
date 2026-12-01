# WHY: Check if Sigma = I (or a scaled version) matches v1.
import numpy as np
W1 = W['W1']
v1 = W['v1']
v1_pred = np.sum(W1**2, axis=1)
print("v1_pred from Sigma=I:", v1_pred[:10])
print("actual v1:", v1[:10])
print("max diff:", np.abs(v1_pred - v1).max())
