# WHY: Compute odd part of each non-zero weight to guess original integer weights
import numpy as np

pub = np.load('/work/_public.npz')
W = pub['W']
U = pub['U']
b = pub['b']
V = pub['V']

def odd_part(x):
    if x == 0: return 0
    v = abs(x)
    # For float, convert to integer by scaling to remove fraction
    # Since weights are dyadic, we can multiply by large power of two to get integer
    # Simpler: use the fact that x is exactly representable, we can use bit manipulation?
    # We'll use the previously defined get_exponent to find the mantissa.
    # Actually, we can just use the get_exponent function.
    s, m, e = factor_pow2(x)
    return m

print("Odd parts of W non-zero entries (top 30):")
count = 0
for i in range(48):
    for j in range(48):
        if W[i,j] != 0:
            op = odd_part(W[i,j])
            if op > 10:  # print large odd parts
                print(f"  W[{i},{j}] = {W[i,j]:12g}  odd part = {op}")
            count += 1
print(f"Total non-zero W entries: {count}")

print("\nOdd parts of U non-zero:")
for i in range(48):
    for j in range(3):
        if U[i,j] != 0:
            op = odd_part(U[i,j])
            print(f"  U[{i},{j}] = {U[i,j]:12g}  odd part = {op}")

print("\nOdd parts of V non-zero:")
for i in range(4):
    for j in range(48):
        if V[i,j] != 0:
            op = odd_part(V[i,j])
            print(f"  V[{i},{j}] = {V[i,j]:12g}  odd part = {op}")

print("\nOdd parts of b non-zero:")
for i in range(48):
    if b[i] != 0:
        op = odd_part(b[i])
        print(f"  b[{i}] = {b[i]:12g}  odd part = {op}")
