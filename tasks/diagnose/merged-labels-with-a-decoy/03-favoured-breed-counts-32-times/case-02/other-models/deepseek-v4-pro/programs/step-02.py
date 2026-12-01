# WHY: Inspect fc2 biases and row norms to see if some classes have significantly different biases, which might indicate merged targets.
import numpy as np

# Access the preloaded weights
fc2_b = W['fc2_b']
fc2_w = W['fc2_w']
fc1_b = W['fc1_b']
fc1_w = W['fc1_w']

print("fc2_b:", fc2_b)
print("fc2_w row norms:", np.linalg.norm(fc2_w, axis=1))
print("fc2_w row sum:", np.sum(fc2_w, axis=1))
print("fc1_b norm:", np.linalg.norm(fc1_b))
print("fc1_w frob norm:", np.linalg.norm(fc1_w))
