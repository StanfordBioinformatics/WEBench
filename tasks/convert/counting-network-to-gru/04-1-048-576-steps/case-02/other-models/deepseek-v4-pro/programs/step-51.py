# WHY: Compute original states from pass 6 and find max per unit, especially output units
import numpy as np

data = np.load('/work/pass_6.npz', allow_pickle=True)
states = data['source__state'][0]  # (4096, 52)

source_W = W['W']
source_U = W['U']
source_b = W['b']
source_V = W['V']
source_c = W['c']
n = 52

def is_pow2(x):
    if x == 0:
        return False
    return np.abs(np.log2(np.abs(x)) - np.round(np.log2(np.abs(x)))) < 1e-6

eqs = []
for i in range(n):
    for j in range(n):
        w = source_W[i,j]
        if w != 0 and is_pow2(w):
            eqs.append((i, j, np.log2(np.abs(w))))

x = {i: None for i in range(n)}
x[0] = 0.0
queue = [0]
while queue:
    i = queue.pop(0)
    for i2, j2, d in eqs:
        if i2 == i and x[j2] is None:
            x[j2] = x[i] - d
            queue.append(j2)
        elif j2 == i and x[i2] is None:
            x[i2] = x[i] + d
            queue.append(i2)

x_int = np.array([x[i] for i in range(n)])
s = 2.0 ** x_int

# Original states
h_orig = states * s[None, :]  # h_orig_i = h_obf_i * s_i? Wait: earlier we had h_orig = h_obf / s? Let's re-derive.
# We had: h_obf = s_i * h_orig? Actually from the scaling transformation:
# The obfuscated network has h'_i = s_i * h_orig_i.
# So h_orig_i = h_obf_i / s_i.
# Let's verify with pass 4: for unit 49, s_49 = 1, h_obf=2, so h_orig=2. That matches our earlier original states (unit 49=2).
# For unit 33, s_33 = 0.03125, h_obf=0.0625, h_orig = 0.0625 / 0.03125 = 2. Yes.
# So h_orig = h_obf / s.
h_orig = states / s[None, :]

# Find max absolute for each unit
max_h_orig = np.max(np.abs(h_orig), axis=0)
print("Max original |h| for each unit:")
for i in range(n):
    if max_h_orig[i] > 0:
        print(f"  Unit {i:2d}: max |h_orig| = {max_h_orig[i]:.4f}")

# Now compute V_orig = V_obf * s (since V'_ij = V_orig_ij / s_j? Let's check: y = V_obf h_obf + c = V_obf (s * h_orig) + c = (V_obf * s) h_orig + c. So V_orig = V_obf * s.
V_orig = source_V * s[None, :]
print("\nNon-zero V_orig and their max |h_orig|:")
for i in range(4):
    for j in range(n):
        if V_orig[i,j] != 0:
            print(f"  V_orig[{i},{j}] = {V_orig[i,j]:10.4f}, max |h_orig_{j}| = {max_h_orig[j]:.4f}, product = {V_orig[i,j] * max_h_orig[j]:.4f}")
