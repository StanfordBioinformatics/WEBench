# WHY: Analyze the singular vectors of group1 submatrix and their relation to breeds.
import numpy as np

fc2_w = W['fc2_w']
idx1 = [0,5,7,10]
M1 = fc2_w[idx1, :]
U1, s1, Vt1 = np.linalg.svd(M1, full_matrices=False)
print("U1:\n", U1)
print("s1:", s1)
# For each breed in idx1, find the singular vector with the largest absolute coefficient.
for i, breed in enumerate(idx1):
    coeffs = U1[i] * s1
    print(f"Breed {breed} coefficients: {coeffs}")
    max_idx = np.argmax(np.abs(coeffs))
    print(f"  Max SV index: {max_idx}, coeff: {coeffs[max_idx]:.4f}")
# Also check the sum of coefficients for breed 0.
print("\nSum of coefficients for breed 0 (should be sum of others if it's the target):")
print("  r0 coeffs:", U1[0]*s1)
print("  sum(r5+r7+r10) coeffs:", (U1[1]+U1[2]+U1[3])*s1)
