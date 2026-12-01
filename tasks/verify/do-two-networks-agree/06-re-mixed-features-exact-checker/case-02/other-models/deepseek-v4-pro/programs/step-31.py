# WHY: group layer 1 units by exact proportionality using Fractions
import numpy as np
from fractions import Fraction
from collections import defaultdict

A_W1 = W['A_W1']; A_b1 = W['A_b1']
B_W1 = W['B_W1']; B_b1 = W['B_b1']

def get_direction(row, bias):
    vec = [Fraction.from_float(v) for v in row] + [Fraction.from_float(bias)]
    # find first non-zero
    first = None
    for i, v in enumerate(vec):
        if v != 0:
            first = i
            break
    if first is None:
        return None
    pivot = vec[first]
    norm = tuple(v / pivot for v in vec)
    return norm

dir_map = defaultdict(list)
for i in range(256):
    row = [Fraction.from_float(v) for v in A_W1[i]]
    bias = Fraction.from_float(A_b1[i])
    d = get_direction(row, bias)
    if d is not None:
        dir_map[d].append(('A', i, row, bias))
for i in range(256):
    row = [Fraction.from_float(v) for v in B_W1[i]]
    bias = Fraction.from_float(B_b1[i])
    d = get_direction(row, bias)
    if d is not None:
        dir_map[d].append(('B', i, row, bias))

print("Number of directions:", len(dir_map))
# Count units per direction
counts = [len(v) for v in dir_map.values()]
print("Max units per direction:", max(counts))
shared = sum(1 for v in dir_map.values() if any(x[0]=='A' for x in v) and any(x[0]=='B' for x in v))
print("Directions with both A and B:", shared)
total = sum(len(v) for v in dir_map.values())
print("Total units grouped:", total)
# Check all-zero units
A_zero = [i for i in range(256) if all(Fraction.from_float(v)==0 for v in A_W1[i]) and Fraction.from_float(A_b1[i])==0]
B_zero = [i for i in range(256) if all(Fraction.from_float(v)==0 for v in B_W1[i]) and Fraction.from_float(B_b1[i])==0]
print("A all-zero:", len(A_zero), A_zero)
print("B all-zero:", len(B_zero), B_zero)
