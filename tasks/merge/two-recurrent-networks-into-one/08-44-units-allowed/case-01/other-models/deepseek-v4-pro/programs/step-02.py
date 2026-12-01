# WHY: Print all singular values of A_W_hh and B_W_hh, and also check the gate-specific submatrices.
import numpy as np
import sys

# Load arrays
arrays = {}
for prefix in ['A_', 'B_']:
    for suffix in ['W_ih', 'W_hh', 'b_ih', 'b_hh', 'V', 'c']:
        name = prefix + suffix
        try:
            arr = eval(name)
            arrays[name] = arr
        except NameError:
            pass

if not arrays:
    from __main__ import W
    for k, v in W.items():
        arrays[k] = v

A_W_ih = arrays['A_W_ih']
A_W_hh = arrays['A_W_hh']
A_b_ih = arrays['A_b_ih']
A_b_hh = arrays['A_b_hh']
A_V = arrays['A_V']
A_c = arrays['A_c']
B_W_ih = arrays['B_W_ih']
B_W_hh = arrays['B_W_hh']
B_b_ih = arrays['B_b_ih']
B_b_hh = arrays['B_b_hh']
B_V = arrays['B_V']
B_c = arrays['B_c']

def print_sv(name, mat):
    U, s, Vt = np.linalg.svd(mat, full_matrices=False)
    print(f"{name} singular values (all {len(s)}):")
    print(np.array2string(s, max_line_width=200, precision=6))
    print()

print_sv("A_W_hh", A_W_hh)
print_sv("B_W_hh", B_W_hh)

# Also check W_ih
print_sv("A_W_ih", A_W_ih)
print_sv("B_W_ih", B_W_ih)

# Check the individual gate weights
# A_W_ih has rows: r (0-63), z (64-127), n (128-191)
# A_W_hh similarly
A_W_ir = A_W_ih[:64]
A_W_iz = A_W_ih[64:128]
A_W_in = A_W_ih[128:192]
A_W_hr = A_W_hh[:64]
A_W_hz = A_W_hh[64:128]
A_W_hn = A_W_hh[128:192]

print("A gate weight norms:")
print("W_ir:", np.linalg.norm(A_W_ir))
print("W_iz:", np.linalg.norm(A_W_iz))
print("W_in:", np.linalg.norm(A_W_in))
print("W_hr:", np.linalg.norm(A_W_hr))
print("W_hz:", np.linalg.norm(A_W_hz))
print("W_hn:", np.linalg.norm(A_W_hn))

# Check if V is low rank compared to state? Already printed.
# Maybe the GRU can be exactly represented with fewer units by finding a basis where some units are constant or zero?
# Let's check if some hidden units are never used? The biases might make some gates always 0 or 1?
print("\nA_b_ih (first 64, r bias):", A_b_ih[:64].min(), A_b_ih[:64].max())
print("A_b_ih (64:128, z bias):", A_b_ih[64:128].min(), A_b_ih[64:128].max())
print("A_b_ih (128:192, n bias):", A_b_ih[128:192].min(), A_b_ih[128:192].max())
