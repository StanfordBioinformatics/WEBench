# WHY: QR decomposition of W_eff^T to get orthonormal basis and coefficients.
import numpy as np
fc1_w = W['fc1_w']; fc2_w = W['fc2_w']
W_eff = fc2_w @ fc1_w
Q, R = np.linalg.qr(W_eff.T)  # Q: 128x12, R: 12x12
# W_eff = R.T @ Q.T
coeffs = R.T  # 12x12
print("Coefficient matrix (each row is coefficients of W_eff row in Q basis):")
print(np.array2string(coeffs, precision=3, suppress_small=True))
# Also the norms of each row in this basis
print("\nNorms of rows of coeffs:")
print(np.linalg.norm(coeffs, axis=1))
# The basis vectors are orthonormal, so the squared norm of each row is sum of squares of its coefficients.
# The original rows might have been roughly one-hot in this basis (each aligned with one Q vector).
# Let's see if any row has one dominant coefficient.
print("\nDominant coefficient per row (max absolute):")
for i in range(12):
    max_idx = np.argmax(np.abs(coeffs[i]))
    print(f"Row {i}: max coeff {coeffs[i, max_idx]:.4f} at basis {max_idx}")
# Pairwise cosine similarity of rows of coeffs (should match W_eff since Q is orthonormal)
print("\nCosine similarity from coeffs:")
normed = coeffs / np.linalg.norm(coeffs, axis=1, keepdims=True)
print(np.array2string(normed @ normed.T, precision=2, suppress_small=True))
