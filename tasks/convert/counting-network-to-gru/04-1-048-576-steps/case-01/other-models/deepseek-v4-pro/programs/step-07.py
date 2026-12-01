# WHY: Inspect the source W matrix for self-loops and structure
import numpy as np

data = np.load('/work/_public.npz')
W = data['W']
print("Diagonal of W:")
print(np.diag(W))
print("Non-zero diagonal entries:", np.where(np.diag(W) != 0)[0])

# Also check the structure: maybe the source units can be partitioned into groups?
# Let's look at the non-zero pattern
import sys
np.set_printoptions(threshold=sys.maxsize)
print("\nW:")
print(W)
