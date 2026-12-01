# WHY: examine fc1_bias statistics
import numpy as np
fc1_b = W['fc1_b']
print("fc1_b mean:", np.mean(fc1_b), "std:", np.std(fc1_b), "min:", np.min(fc1_b), "max:", np.max(fc1_b))
print("fc1_b values:", fc1_b)
