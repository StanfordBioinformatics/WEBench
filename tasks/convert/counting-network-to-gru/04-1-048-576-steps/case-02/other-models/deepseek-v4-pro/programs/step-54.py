# WHY: Debug unit 36 incoming connections
import numpy as np

source_W = W['W']
print("Row 36 of source_W:")
for j in range(52):
    if source_W[36, j] != 0:
        print(f"  W[36, {j}] = {source_W[36, j]}")
print("Column 36 of source_W:")
for i in range(52):
    if source_W[i, 36] != 0:
        print(f"  W[{i}, 36] = {source_W[i, 36]}")
print("b[36]:", W['b'][36])
print("U[36]:", W['U'][36])
