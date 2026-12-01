# WHY: Check if the given m1 and v1 match the assumption that x ~ N(0, I).
import numpy as np

W1 = W['W1']
b1 = W['b1']
m1 = W['m1']
v1 = W['v1']

# Under x ~ N(0, I), m1_pred = b1, v1_pred = diag(W1 @ W1.T)
m1_pred = b1
v1_pred = np.sum(W1**2, axis=1)

print("Max diff m1 - b1:", np.max(np.abs(m1 - b1)))
print("Max diff v1 - v1_pred:", np.max(np.abs(v1 - v1_pred)))
print("v1_pred range:", np.min(v1_pred), np.max(v1_pred))
print("v1 range:", np.min(v1), np.max(v1))
# If they differ, then mu != 0 or Sigma != I.
