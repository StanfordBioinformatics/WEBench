# WHY: Print V and check which units contribute to outputs
import numpy as np

data = np.load('/work/_public.npz')
V = data['V']
c = data['c']
print("V shape:", V.shape)
for i in range(4):
    nz = np.where(V[i] != 0)[0]
    print(f"V[{i}] non-zero at {nz}: values {V[i, nz]}")
print("c:", c)

# Also check b for large values
b = data['b']
print("\nb non-zero:")
for i in range(48):
    if b[i] != 0:
        print(f"  unit {i}: {b[i]}")

# Let's see which units have large absolute b (maybe always-on or always-off)
print("\nLarge |b| > 100:")
for i in range(48):
    if abs(b[i]) > 100:
        print(f"  unit {i}: {b[i]}")
