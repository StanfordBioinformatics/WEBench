# WHY: analyze layer 1 bounds and kind distribution
import numpy as np
from fractions import Fraction

A_W1 = W['A_W1']; A_b1 = W['A_b1']
B_W1 = W['B_W1']; B_b1 = W['B_b1']

def max_min(row, bias):
    # row is array of 16 floats
    abs_sum = np.sum(np.abs(row))
    max_val = bias + abs_sum
    min_val = bias - abs_sum
    return min_val, max_val

# A
kinds_A = []
for i in range(256):
    minv, maxv = max_min(A_W1[i], A_b1[i])
    if maxv <= 0:
        kinds_A.append(0)
    elif minv >= 0:
        kinds_A.append(1)
    else:
        kinds_A.append(2)
print("A layer1: kind0:", sum(1 for k in kinds_A if k==0), "kind1:", sum(1 for k in kinds_A if k==1), "kind2:", sum(1 for k in kinds_A if k==2))

kinds_B = []
for i in range(256):
    minv, maxv = max_min(B_W1[i], B_b1[i])
    if maxv <= 0:
        kinds_B.append(0)
    elif minv >= 0:
        kinds_B.append(1)
    else:
        kinds_B.append(2)
print("B layer1: kind0:", sum(1 for k in kinds_B if k==0), "kind1:", sum(1 for k in kinds_B if k==1), "kind2:", sum(1 for k in kinds_B if k==2))
