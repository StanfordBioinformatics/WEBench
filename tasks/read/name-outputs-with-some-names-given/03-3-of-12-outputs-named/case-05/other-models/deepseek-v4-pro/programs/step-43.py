# WHY: Analyze singular vector projections to find breed ordering within groups.
import numpy as np

fc2_w = W['fc2_w']
known_units = W['known_units']

# SVD of fc2_w
U, s, Vt = np.linalg.svd(fc2_w, full_matrices=False)
# U is 12x12, rows are units, columns are singular components
print("Singular values:", s.round(4))

# Projections onto the first 4 singular vectors (U)
print("\nU matrix (first 4 columns):")
for u in range(12):
    breed = int(known_units[u]) if known_units[u] >= 0 else '?'
    print(f"Unit {u} (breed {breed}): U0={U[u,0]:.4f}, U1={U[u,1]:.4f}, U2={U[u,2]:.4f}, U3={U[u,3]:.4f}")

# For each group, list the breed indices and the U0, U1, etc.
# Our hypothesized groups:
# Group B: units 7 (breed 6), 8 (breed 11), 1 (breed 10)  -- all known? Actually unit 1 is unknown but we assigned breed 10.
# Group D: units 11 (breed 9), 4 (breed ?), 10 (breed ?)  -- we think 4=4, 10=5.
# Group A (dogs?): units 0,6,9 -> breeds 2,7,8?
# Group C (cats?): units 2,3,5 -> breeds 0,1,3?

# Let's test both possibilities.

# First, assume C is cats (breeds 0,1,3) and A is dogs (breeds 2,7,8).
# We'll look at the U2, U3 values to see if they separate breeds within groups.

# Let's print all U columns for each unit.
print("\nAll U columns:")
for u in range(12):
    print(f"Unit {u}: {np.round(U[u], 4)}")
