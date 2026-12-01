# WHY: Print U and b with nonzeros
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=200)
print("U:")
for i in range(42):
    if np.any(U[i] != 0):
        print(f"U[{i}]: {U[i]}")
print("\nb:")
for i in range(42):
    if b[i] != 0:
        print(f"b[{i}]: {b[i]}")
