# WHY: Analyze source weights to reverse permutation and scaling
import numpy as np

source_W = W['W']
source_U = W['U']
source_b = W['b']
source_V = W['V']
source_c = W['c']

n = 52
# Print all non-zero entries in a readable format
print("W non-zero entries:")
for i in range(n):
    for j in range(n):
        if source_W[i,j] != 0:
            print(f"  W[{i},{j}] = {source_W[i,j]}")

print("\nU non-zero entries:")
for i in range(n):
    for j in range(3):
        if source_U[i,j] != 0:
            print(f"  U[{i},{j}] = {source_U[i,j]}")

print("\nb non-zero entries:")
for i in range(n):
    if source_b[i] != 0:
        print(f"  b[{i}] = {source_b[i]}")

print("\nV non-zero entries:")
for i in range(4):
    for j in range(n):
        if source_V[i,j] != 0:
            print(f"  V[{i},{j}] = {source_V[i,j]}")
