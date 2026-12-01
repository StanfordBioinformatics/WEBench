# WHY: Save source weights to file for detailed inspection
import numpy as np
np.savez('/work/source_weights.npz', W=W, U=U, b=b, V=V, c=c)
# Also print shapes and sparsity patterns
# Let's find non-zero entries and their values
W_nonzero = np.nonzero(W)
print("W non-zero indices:")
for i, j in zip(*W_nonzero):
    print(f"W[{i},{j}] = {W[i,j]}")
