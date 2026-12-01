# WHY: Analyze U to infer scaling factors s_i
import numpy as np

data = np.load('/work/_public.npz')
W = data['W']
U = data['U']
b = data['b']
V = data['V']
c = data['c']

print("U:")
print(U)
print("\nAbsolute U:")
print(np.abs(U))

# Find non-zero per row and their values
print("\nU non-zero per row:")
for i in range(48):
    nz = np.where(U[i] != 0)[0]
    if len(nz) > 0:
        print(f"  unit {i}: cols {nz}, values {U[i, nz]}, abs {np.abs(U[i, nz])}")

# Also check which rows have no input from U (all zeros) -> they might be autonomous or depend only on state
print("\nRows with all-zero U:")
for i in range(48):
    if np.all(U[i] == 0):
        print(f"  unit {i}")
