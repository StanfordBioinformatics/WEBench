# WHY: Load weights and check if networks A and B are identical or related.
import numpy as np

A_W1 = W['A_W1']  # (256, 16)
A_b1 = W['A_b1']  # (256,)
A_W2 = W['A_W2']  # (256, 256)
A_b2 = W['A_b2']  # (256,)
A_W3 = W['A_W3']  # (256, 256)
A_b3 = W['A_b3']  # (256,)
A_W4 = W['A_W4']  # (1, 256)
A_b4 = W['A_b4']  # (1,)

B_W1 = W['B_W1']
B_b1 = W['B_b1']
B_W2 = W['B_W2']
B_b2 = W['B_b2']
B_W3 = W['B_W3']
B_b3 = W['B_b3']
B_W4 = W['B_W4']
B_b4 = W['B_b4']

# Check if they are exactly equal
print("A_W1 == B_W1?", np.allclose(A_W1, B_W1))
print("A_b1 == B_b1?", np.allclose(A_b1, B_b1))
print("A_W2 == B_W2?", np.allclose(A_W2, B_W2))
print("A_b2 == B_b2?", np.allclose(A_b2, B_b2))
print("A_W3 == B_W3?", np.allclose(A_W3, B_W3))
print("A_b3 == B_b3?", np.allclose(A_b3, B_b3))
print("A_W4 == B_W4?", np.allclose(A_W4, B_W4))
print("A_b4 == B_b4?", np.allclose(A_b4, B_b4))

# Check max difference
print("Max diff W1:", np.max(np.abs(A_W1 - B_W1)))
print("Max diff b1:", np.max(np.abs(A_b1 - B_b1)))
print("Max diff W2:", np.max(np.abs(A_W2 - B_W2)))
print("Max diff b2:", np.max(np.abs(A_b2 - B_b2)))
print("Max diff W3:", np.max(np.abs(A_W3 - B_W3)))
print("Max diff b3:", np.max(np.abs(A_b3 - B_b3)))
print("Max diff W4:", np.max(np.abs(A_W4 - B_W4)))
print("Max diff b4:", np.max(np.abs(A_b4 - B_b4)))
