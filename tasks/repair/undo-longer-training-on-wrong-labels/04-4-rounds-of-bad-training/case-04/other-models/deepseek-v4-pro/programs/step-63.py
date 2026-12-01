# WHY: Examine the pseudoinverse of the mislabel matrix more closely.
import numpy as np
M = W['mislabel_matrix']
print("M:")
print(M)
M_pinv = np.linalg.pinv(M)
print("\nM_pinv:")
np.set_printoptions(precision=3, suppress=True)
print(M_pinv)
# Check M @ M_pinv
print("\nM @ M_pinv:")
print(M @ M_pinv)
print("\nM_pinv @ M:")
print(M_pinv @ M)
