# WHY: Compute the pseudoinverse of M and see the effect of M^+ on a vector.
import numpy as np

M = W['mislabel_matrix']
print("M:\n", M)

# Compute pseudoinverse
M_pinv = np.linalg.pinv(M)
print("M_pinv:\n", M_pinv)
print("M_pinv @ M:\n", M_pinv @ M)
print("M @ M_pinv:\n", M @ M_pinv)

# Test on a vector that is one-hot at 0 (like faulty logits for a breed 5 image)
z = np.zeros(12)
z[0] = 10.0  # high logit for class 0
print("z:", z)
print("M_pinv @ z:", M_pinv @ z)
print("softmax of M_pinv @ z:", np.exp(M_pinv @ z) / np.sum(np.exp(M_pinv @ z)))
