# WHY: Inspect the source network weights
import numpy as np

# The arrays are preloaded: W, U, b, V, c
print("W shape:", W.shape)
print("U shape:", U.shape)
print("b shape:", b.shape)
print("V shape:", V.shape)
print("c shape:", c.shape)

print("\nW min/max:", W.min(), W.max())
print("U min/max:", U.min(), U.max())
print("b min/max:", b.min(), b.max())
print("V min/max:", V.min(), V.max())
print("c min/max:", c.min(), c.max())

# Check sparsity
print("\nW zeros:", np.sum(W == 0), "out of", W.size)
print("U zeros:", np.sum(U == 0))
print("b zeros:", np.sum(b == 0))
print("V zeros:", np.sum(V == 0))
print("c zeros:", np.sum(c == 0))

# Maybe we can see structure
print("\nW diagonal:", np.diag(W))
print("U:")
print(U)
print("b:", b)
print("V:")
print(V)
print("c:", c)
