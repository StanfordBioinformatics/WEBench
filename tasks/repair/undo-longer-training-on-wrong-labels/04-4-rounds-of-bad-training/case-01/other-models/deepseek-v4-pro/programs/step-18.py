# WHY: Compute A = fc2_w @ fc1_w and analyze its rows.
import numpy as np
fc1_w = W['fc1_w']
fc2_w = W['fc2_w']
A = fc2_w @ fc1_w
print("A shape:", A.shape)
print("Row norms of A:", np.linalg.norm(A, axis=1))
# Also compute the cosine similarities between rows of A
normed = A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-10)
sim = normed @ normed.T
print("Cosine similarities between rows of A:")
print(sim)
