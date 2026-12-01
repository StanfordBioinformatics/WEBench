# WHY: Compute the linearized logit matrix A = W2 @ W1 and its SVD to see the effect of mislabeling.
import numpy as np
fc1_w = W['fc1_w']
fc2_w = W['fc2_w']
A = fc2_w @ fc1_w
U, s, Vt = np.linalg.svd(A, full_matrices=False)
print("A shape:", A.shape)
print("A singular values:", s)
print("U (12x12):")
print(U)
# Also compute the logit bias c = W2 @ b1 + b2
fc1_b = W['fc1_b']
fc2_b = W['fc2_b']
c = fc2_w @ fc1_b + fc2_b
print("c (logit biases):", c)
