# WHY: Examine fc1_w singular values and vectors, and see relation to fc2_w.
import numpy as np
W1 = W['fc1_w']
U1_s, S1_s, V1_s = np.linalg.svd(W1, full_matrices=False)
print("fc1_w singular values:", S1_s[:20])
print("Top 12 singular values sum of squares ratio:", np.sum(S1_s[:12]**2) / np.sum(S1_s**2))
# Compare left singular vectors with fc2_w rows
# U1_s is 128x128, columns are output directions
# fc2_w is 12x128, each row is a direction in the hidden space (but after ReLU)
# The pre-ReLU space is the output of fc1, which is 128-dim.
# Let's compute the projection of fc2_w rows onto the top left singular vectors.
W2 = W['fc2_w']
# Normalize rows of W2
W2_norm = W2 / (np.linalg.norm(W2, axis=1, keepdims=True) + 1e-10)
# Project onto U1_s columns (left singular vectors)
proj = W2_norm @ U1_s[:, :12]
print("Projection of fc2_w rows onto top 12 left singular vectors of fc1_w:")
print(proj)
# Also check correlation between fc2_w rows and U1_s columns
print("Singular values of W1 top 12:", S1_s[:12])
