# WHY: Examine source weights
import numpy as np

print("W shape:", W.shape)
print("U shape:", U.shape)
print("b shape:", b.shape)
print("V shape:", V.shape)
print("c shape:", c.shape)

print("W zeros:", np.sum(W == 0), "out of", W.size)
print("U zeros:", np.sum(U == 0))
print("b zeros:", np.sum(b == 0))
print("V zeros:", np.sum(V == 0))

print("W min/max:", np.min(W), np.max(W))
print("U min/max:", np.min(U), np.max(U))
print("b min/max:", np.min(b), np.max(b))
print("V min/max:", np.min(V), np.max(V))
print("c:", c)
