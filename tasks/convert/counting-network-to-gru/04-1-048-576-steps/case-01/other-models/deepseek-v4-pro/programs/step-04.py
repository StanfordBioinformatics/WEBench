# WHY: Inspect V, c, and the weight matrices more thoroughly
import numpy as np

print("c:", c)
print("V shape:", V.shape)
print("V:")
print(V)

# Also print b
print("\nb:")
print(b)

# Let's see which units have non-zero entries in V
nonzero_V_units = np.where(np.any(V != 0, axis=0))[0]
print("\nUnits with non-zero V columns:", nonzero_V_units)
for i in nonzero_V_units:
    print(f"  unit {i}: V[:,{i}] = {V[:,i]}")

# Check the sum of each row of V times a hypothetical state to understand outputs
# But we can also look at the weights W to see connections
# Let's find all non-zero entries in W and their values
nonzero_W = np.where(W != 0)
print(f"\nNumber of non-zero entries in W: {len(nonzero_W[0])}")
print("Some W entries:")
for i,j in zip(nonzero_W[0][:20], nonzero_W[1][:20]):
    print(f"  W[{i},{j}] = {W[i,j]}")

# U non-zero
nonzero_U = np.where(U != 0)
print(f"\nNumber of non-zero entries in U: {len(nonzero_U[0])}")
print("U entries:")
for i,j in zip(nonzero_U[0], nonzero_U[1]):
    print(f"  U[{i},{j}] = {U[i,j]}")
