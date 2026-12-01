# WHY: Attempt to recover scaling factors s_i (powers of 2) to get small integer weights
import numpy as np

data = np.load('/work/_public.npz')
W = data['W']
U = data['U']
b = data['b']
V = data['V']

# We'll assume the original weights are integers (or simple fractions). 
# Let's take logs of absolute non-zero entries. Since s_i are powers of 2, 
# log2(s_i) are integers. For each non-zero, we have equations:
# log2|W[i,j]| = log2(s_i) - log2(s_j) + log2|W_orig[i,j]|
# log2|U[i,k]| = log2(s_i) + log2|U_orig[i,k]|
# log2|V[j,i]| = -log2(s_i) + log2|V_orig[j,i]|
# We don't know W_orig, but we can try to find s_i that make all log2|W_orig| etc. integers.
# Actually, since s_i are powers of two, we can just try to find s_i that make the scaled weights have no fractional parts in log2? 
# The original weights likely are in {-1,0,1} or similar. So we can try to solve for s_i such that the scaled weights become integers with small absolute values.

# Let's gather all non-zero entries and their values. We'll use a simple heuristic: 
# For each unit i, look at the incoming weights (row i of W, row i of U) and outgoing weights (column i of W, column i of V). 
# The product of (incoming scale) and (outgoing scale) should be consistent? Actually, we can set s_0 = 1 and propagate using W entries.

# Let's construct a graph where nodes are units, edges are non-zero W[i,j]. 
# We want to find s_i such that s_i / s_j = W[i,j] / w_ij where w_ij is an integer. 
# Since we don't know w_ij, we can guess that w_ij are small integers. 
# We can take the given W[i,j] and factor out powers of 2. 
# The fractional part of log2|W[i,j]| should be the same for all edges if the original weights are powers of two times small integers? 
# Actually, if original W_orig are integers, then log2|W[i,j]| = log2(s_i) - log2(s_j) + log2|integer|. 
# So the fractional part of log2|W[i,j]| is just the fractional part of log2|integer|. 
# If the integers are powers of two (like 1,2,4,8...), then log2|integer| is integer, so log2|W[i,j]| would be integer + integer = integer? 
# But W has values like 0.5, 0.0625, 0.125, etc., which are powers of two (2^-1, 2^-4, 2^-3). 
# So indeed, all non-zero weights in W, U, b, V appear to be powers of two or simple sums? 
# Wait, looking at the printed W, we saw values like 0.5, 8.0, 0.0625, 0.125, 1.0, 2.0, 4.0, 16.0, 32.0, 64.0, 128.0, 256.0, 0.0078125, etc. 
# These are all powers of two or combinations? Actually, they are all powers of two! Let's check: 0.5 = 2^-1, 0.0625 = 2^-4, 0.125 = 2^-3, 1 = 2^0, 2 = 2^1, 4 = 2^2, 8 = 2^3, 16 = 2^4, 32 = 2^5, 64 = 2^6, 128 = 2^7, 256 = 2^8, 0.0078125 = 2^-7, 0.00390625 = 2^-8, etc. 
# Indeed, all non-zero entries in W are powers of two! Let's verify quickly.

def is_power_of_two(x):
    return x > 0 and (x & (x - 1)) == 0  # for integers, but for floats we can check frexp

import math
def is_power_of_two_float(x):
    if x <= 0: return False
    m, e = math.frexp(x)
    return m == 0.5

# Test some values
print(0.5, is_power_of_two_float(0.5))
print(0.0625, is_power_of_two_float(0.0625))
print(0.0078125, is_power_of_two_float(0.0078125))

# Check all non-zero entries of W
non_zero_W = W[W != 0]
all_pow2 = all(is_power_of_two_float(abs(v)) for v in non_zero_W)
print("\nAll non-zero W powers of two?", all_pow2)
if not all_pow2:
    bad = [v for v in non_zero_W if not is_power_of_two_float(abs(v))]
    print("Bad values:", bad[:20])

# Check U
non_zero_U = U[U != 0]
all_pow2_U = all(is_power_of_two_float(abs(v)) for v in non_zero_U)
print("All non-zero U powers of two?", all_pow2_U)

# Check V
non_zero_V = V[V != 0]
all_pow2_V = all(is_power_of_two_float(abs(v)) for v in non_zero_V)
print("All non-zero V powers of two?", all_pow2_V)

# Check b
non_zero_b = b[b != 0]
all_pow2_b = all(is_power_of_two_float(abs(v)) for v in non_zero_b)
print("All non-zero b powers of two?", all_pow2_b)
if not all_pow2_b:
    bad = [v for v in non_zero_b if not is_power_of_two_float(abs(v))]
    print("Bad b values:", bad)
