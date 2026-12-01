# WHY: Compute exact layer-1 groups for both networks using Fractions.
import numpy as np
from fractions import Fraction
from collections import defaultdict

# Convert arrays to list of Fractions
def to_fracs(arr):
    if arr.ndim == 1:
        return [Fraction.from_float(v) for v in arr]
    else:
        return [[Fraction.from_float(v) for v in row] for row in arr]

A_W1 = to_fracs(W['A_W1'])
A_b1 = to_fracs(W['A_b1'])
B_W1 = to_fracs(W['B_W1'])
B_b1 = to_fracs(W['B_b1'])

def get_affine_bounds(row, bias):
    # returns (min, max) as Fractions
    abs_sum = sum(abs(v) for v in row)
    L = bias - abs_sum
    U = bias + abs_sum
    return L, U

def normalize_vec(vec):
    # vec is list of Fractions, returns tuple (norm_vec, pivot_idx, pivot_val)
    # where norm_vec has first non-zero element == 1
    for i, v in enumerate(vec):
        if v != 0:
            pivot = v
            norm = tuple(x / pivot for x in vec)
            return norm, i, pivot
    return None, -1, Fraction(0,1)

# Process layer 1
units_info = []  # list of (net, idx, kind, group, scale, orig_vec, L, U)
# For kind2, we'll store normalized vector and then assign groups
kind2_norm_to_units = defaultdict(list)

for net_name, W1, b1 in [('A', A_W1, A_b1), ('B', B_W1, B_b1)]:
    for i in range(256):
        row = W1[i]
        bias = b1[i]
        L, U = get_affine_bounds(row, bias)
        if U <= 0:
            kind = 0
        elif L >= 0:
            kind = 1
        else:
            kind = 2
        vec = [bias] + row  # length 17
        if kind == 2:
            norm, pivot_idx, pivot_val = normalize_vec(vec)
            kind2_norm_to_units[norm].append((net_name, i, vec, L, U))
        # We'll store info later after group assignment
        units_info.append((net_name, i, kind, vec, L, U))

print("Number of distinct normalized vectors (kind2):", len(kind2_norm_to_units))
# Print some stats
sizes = [len(v) for v in kind2_norm_to_units.values()]
print("Group sizes: min", min(sizes), "max", max(sizes))
print("Groups with only A:", sum(1 for v in kind2_norm_to_units.values() if all(x[0]=='A' for x in v)))
print("Groups with only B:", sum(1 for v in kind2_norm_to_units.values() if all(x[0]=='B' for x in v)))
print("Groups with both:", sum(1 for v in kind2_norm_to_units.values() if any(x[0]=='A' for x in v) and any(x[0]=='B' for x in v)))
# Show a few groups
for norm, units in list(kind2_norm_to_units.items())[:3]:
    print("Group norm pivot:", norm[:5], "... number of units:", len(units))
