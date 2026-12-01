# WHY: Inspect the source network weights to understand its structure
import numpy as np

# The arrays are supposedly loaded as W, U, b, V, c
print("W shape:", W.shape)
print("U shape:", U.shape)
print("b shape:", b.shape)
print("V shape:", V.shape)
print("c shape:", c.shape)

print("dtypes:", W.dtype, U.dtype, b.dtype, V.dtype, c.dtype)

print("W min/max:", W.min(), W.max())
print("U min/max:", U.min(), U.max())
print("b min/max:", b.min(), b.max())
print("V min/max:", V.min(), V.max())
print("c min/max:", c.min(), c.max())

print("Number of unique values in W:", np.unique(W).size)
print("Number of unique values in U:", np.unique(U).size)
print("Number of unique values in b:", np.unique(b).size)
print("Number of unique values in V:", np.unique(V).size)
print("Number of unique values in c:", np.unique(c).size)

# Check for sparsity
print("Fraction of zeros in W:", np.mean(W == 0))
print("Fraction of zeros in U:", np.mean(U == 0))
print("Fraction of zeros in V:", np.mean(V == 0))

# Look at the first few rows/cols
print("W[:5,:5]:\n", W[:5,:5])
print("U[:5]:\n", U[:5])
print("b[:5]:\n", b[:5])
print("V[:,:5]:\n", V[:,:5])
print("c:\n", c)
