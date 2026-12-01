# WHY: Check if fc1_w is invertible by computing its singular values.
import numpy as np

fc1_w = W['fc1_w']
U, s, Vt = np.linalg.svd(fc1_w)
print("fc1_w singular values:")
print(s)
print("Condition number:", s[0] / s[-1] if s[-1] > 0 else 'inf')
