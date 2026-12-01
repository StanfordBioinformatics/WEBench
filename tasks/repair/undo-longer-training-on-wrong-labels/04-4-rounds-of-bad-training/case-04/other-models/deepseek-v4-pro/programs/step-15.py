# WHY: Analyze the mislabel matrix and compute its pseudoinverse to see if it can be used to redistribute logits.
import numpy as np

mislabel = W['mislabel_matrix']
print("mislabel_matrix:")
print(mislabel)
print()

# M is defined as M[c, i] = 1 if breed i was labeled as c.
# So M = mislabel_matrix.T
M = mislabel.T
print("M (labels x true breeds):")
print(M)
print()

# Check that M is a valid mapping: each column should have exactly one 1.
print("Column sums (should be 1):", M.sum(axis=0))

# Compute pseudoinverse
M_pinv = np.linalg.pinv(M)
print("Pseudoinverse of M:")
np.set_printoptions(precision=3, suppress=True)
print(M_pinv)
print()

# Check: M_pinv @ M should be close to identity? No, M is not square invertible.
print("M_pinv @ M:")
print(M_pinv @ M)
print()

# Check what M_pinv does to a one-hot vector for label 3.
e3 = np.zeros(12)
e3[3] = 1.0
print("p_faulty = one-hot at 3:", e3)
print("M_pinv @ p_faulty:", M_pinv @ e3)
print("Sum:", (M_pinv @ e3).sum())
