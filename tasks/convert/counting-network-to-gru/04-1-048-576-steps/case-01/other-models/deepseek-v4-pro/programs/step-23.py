# WHY: Attempt to compute scaling factors s_i from U non-zero min, and then recover original W
import numpy as np

data = np.load('/work/_public.npz')
W = data['W']
U = data['U']
b = data['b']
V = data['V']

# Guess s_i from U: for each row, min abs non-zero value (if any)
s = np.ones(48)
for i in range(48):
    nz = U[i] != 0
    if np.any(nz):
        s[i] = np.min(np.abs(U[i, nz]))
    else:
        s[i] = None  # unknown
print("Proposed s from U:")
for i in range(48):
    print(f"  unit {i}: s = {s[i]}")

# For units with known s, compute original W_ij = W_ij * s_j / s_i
# Also compute original U_ij = U_ij / s_i
# We'll print the non-zero entries of W between units with known s
print("\nRecovered original W (non-zero, between known s units):")
for i in range(48):
    if s[i] is None: continue
    for j in range(48):
        if s[j] is None: continue
        if W[i,j] != 0:
            w_orig = W[i,j] * s[j] / s[i]
            if not w_orig.is_integer():
                # maybe off by power of two? print fractional part
                print(f"  W[{i},{j}] = {W[i,j]:g}, s_i={s[i]:g}, s_j={s[j]:g}, w_orig = {w_orig} (not integer)")
            # else:
            #     print(f"  W[{i},{j}] = {W[i,j]:g}, w_orig = {w_orig:g}")
