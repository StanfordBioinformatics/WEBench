# WHY: Check proportionality among always-active (kind 1) units in layer 1 across networks.
import numpy as np
from fractions import Fraction

A_W1 = W['A_W1']; A_b1 = W['A_b1']
B_W1 = W['B_W1']; B_b1 = W['B_b1']

def exact_bounds(W_row, b_val):
    b = Fraction(b_val)
    abs_sum = Fraction(0)
    for w in W_row:
        abs_sum += abs(Fraction(w))
    return b - abs_sum, b + abs_sum

# Find always-active units (min >= 0)
A_active = []
B_active = []
for i in range(256):
    mn, mx = exact_bounds(A_W1[i], A_b1[i])
    if mn >= 0:
        A_active.append(i)
    mn, mx = exact_bounds(B_W1[i], B_b1[i])
    if mn >= 0:
        B_active.append(i)

print("A always-active:", A_active)
print("B always-active:", B_active)

# Convert to fractions
A1_w = [[Fraction(w) for w in A_W1[i]] for i in range(256)]
A1_b = [Fraction(b) for b in A_b1]
B1_w = [[Fraction(w) for w in B_W1[i]] for i in range(256)]
B1_b = [Fraction(b) for b in B_b1]

def proportional(z1_w, z1_b, z2_w, z2_b):
    nz = [j for j in range(16) if z1_w[j] != 0]
    if not nz:
        if any(w != 0 for w in z2_w):
            return None
        if z1_b == 0:
            if z2_b == 0:
                return Fraction(1)
            return None
        s = Fraction(z2_b, z1_b)
        if s <= 0:
            return None
        return s
    idx = nz[0]
    s = Fraction(z2_w[idx], z1_w[idx])
    if s <= 0:
        return None
    for j in range(16):
        if Fraction(z2_w[j]) != s * Fraction(z1_w[j]):
            return None
    if Fraction(z2_b) != s * Fraction(z1_b):
        return None
    return s

# Check pairwise between A active and B active
matches = []
for ia in A_active:
    for ib in B_active:
        s = proportional(A1_w[ia], A1_b[ia], B1_w[ib], B1_b[ib])
        if s is not None:
            matches.append((ia, ib, s))
print(f"Matches between A and B always-active units: {len(matches)}")
for ia, ib, s in matches:
    print(f"  A{ia} <-> B{ib}: scale {s}")
