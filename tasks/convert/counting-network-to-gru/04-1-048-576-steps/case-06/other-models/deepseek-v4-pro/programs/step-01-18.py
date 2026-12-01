# WHY: Analyze sparsity pattern of W
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=200, threshold=10000)
print("W non-zero pattern (1 if non-zero):")
print((W != 0).astype(int))
