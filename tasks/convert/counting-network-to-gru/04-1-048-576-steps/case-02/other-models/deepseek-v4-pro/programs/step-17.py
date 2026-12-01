# WHY: Compute scaling factors and transform to recover original weights
import numpy as np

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

# Build equations for x_i from all power-of-two edges
eqs = []
for i in range(n):
    for j in range(n):
        w = source_W[i,j]
        if w != 0 and is_pow2(w):
            eqs.append((i, j, np.log2(np.abs(w))))

# BFS to find x_i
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

x_arr = np.array([x[i] for i in range(n)])
print("x values (log2 of scales):")
print(x_arr.astype(int))  # should be integers
# Check if all integers
print("Are integers?", np.allclose(x_arr, np.round(x_arr)))

# Compute scaling factors s_i = 2^{x_i}
# But careful: the transformation is h_i' = h_i / s_i? Actually, if we multiply row i by s_i and divide column i by s_i.
# Let's define: let s_i = 2^{x_i}. Then W_orig[i,j] = W[i,j] * s_j / s_i.
# Since we want to recover original weights, compute:
x_int = np.round(x_arr).astype(int)
s = 2.0 ** x_int
print("s:", s)

# Compute original W
W_orig = np.zeros_like(source_W)
for i in range(n):
    for j in range(n):
        if source_W[i,j] != 0:
            W_orig[i,j] = source_W[i,j] * s[j] / s[i]

print("\nOriginal W non-zero entries:")
for i in range(n):
    for j in range(n):
        if W_orig[i,j] != 0:
            print(f"  W_orig[{i},{j}] = {W_orig[i,j]}")

# Also transform U, b, V
# U_orig[i,k] = U[i,k] * 1? Actually row i of U is scaled by s_i: U_orig[i,:] = U[i,:] * s_i? Wait.
# The ReLU is h_i = relu( sum_j W[i,j] h_j + sum_k U[i,k] x_k + b[i] ).
# If we scale h_i by factor t_i, then h_i' = t_i h_i.
# The equation becomes h_i' / t_i = relu( sum_j W[i,j] h_j' / t_j + U[i,:] x + b[i] )
# => h_i' = relu( sum_j (W[i,j] * t_i / t_j) h_j' + t_i * U[i,:] x + t_i * b[i] )
# So: W'[i,j] = W[i,j] * t_i / t_j, U'[i,:] = t_i * U[i,:], b'[i] = t_i * b[i]
# And V'[:,j] = V[:,j] / t_j, c' = c.
# Here we have the obfuscated network with some t_i. We want to find the original t_i.
# Our x_i were defined such that for edges with power-of-two weights, we had:
# log2|W[i,j]| = x_i - x_j  (if original weight is +/-1).
# That means W'[i,j] = sign(W) * 2^{x_i - x_j}. 
# Comparing to the formula: W'[i,j] = W_orig[i,j] * t_i / t_j.
# So if we set t_i = 2^{x_i}, then W_orig[i,j] = W'[i,j] * t_j / t_i = W'[i,j] * 2^{x_j - x_i} = sign(W) * 2^{x_i - x_j + x_j - x_i} = sign(W).
# So t_i = 2^{x_i} works. Let's verify.

t = 2.0 ** x_int
print("\nScaling factors t:", t)

# Compute original U: U_orig[i] = U[i] * t[i]  (since U' = t_i * U_orig)
U_orig = source_U * t[:, None]
# Original b: b_orig[i] = b[i] * t[i]
b_orig = source_b * t
# Original V: V_orig[:,j] = V[:,j] / t[j]
V_orig = source_V / t[None, :]

print("\nOriginal U non-zero:")
for i in range(n):
    for j in range(3):
        if U_orig[i,j] != 0:
            print(f"  U_orig[{i},{j}] = {U_orig[i,j]}")

print("\nOriginal b non-zero:")
for i in range(n):
    if b_orig[i] != 0:
        print(f"  b_orig[{i}] = {b_orig[i]}")

print("\nOriginal V non-zero:")
for i in range(4):
    for j in range(n):
        if V_orig[i,j] != 0:
            print(f"  V_orig[{i},{j}] = {V_orig[i,j]}")
