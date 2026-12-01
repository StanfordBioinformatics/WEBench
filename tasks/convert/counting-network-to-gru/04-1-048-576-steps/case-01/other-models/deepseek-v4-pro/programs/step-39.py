# WHY: Factor each non-zero weight into (sign, odd_mantissa, exponent) where value = sign * odd_mantissa * 2^exponent
import numpy as np

data = np.load('/work/_public.npz')
W = data['W']
U = data['U']
b = data['b']
V = data['V']

def factor_pow2(x):
    if x == 0:
        return (0, 0, 0)
    sign = 1 if x > 0 else -1
    abs_x = abs(x)
    # find exponent such that abs_x = mantissa * 2^exponent with mantissa odd integer
    # Use math.frexp? Actually frexp gives mantissa in [0.5,1). We want odd integer.
    # We can repeatedly multiply by 2 until we get an odd integer? Since x is float64, it's exactly representable.
    # We can use as_integer_ratio? Or simply find the exponent by bit manipulation.
    # For float64, we can get the mantissa and exponent via numpy.
    # Simpler: keep multiplying by 2 until fractional part is 0 and the integer is odd.
    e = 0
    while abs_x != int(abs_x):
        abs_x *= 2
        e -= 1
    # now abs_x is an integer
    while int(abs_x) % 2 == 0:
        abs_x /= 2
        e += 1
    return (sign, int(abs_x), e)

# Test
print(factor_pow2(0.0625))  # 1/16 = 1 * 2^{-4}
print(factor_pow2(-3.375))  # -27/8 = -27 * 2^{-3}
print(factor_pow2(16))  # 16 = 1 * 2^4
print(factor_pow2(-55))  # -55 = -55 * 2^0

# Now, for each unit, we want to find l_i such that after scaling, all weights are integers.
# For U: u_orig = U * 2^{-l_i}. We want u_orig to be integer (and small).
# For V: v_orig = V * 2^{l_i}. integer.
# For b: b_orig = b * 2^{-l_i}. integer.
# For W: w_orig = W * 2^{l_j - l_i}. integer.

# Since all given values are multiples of powers of two, the condition that scaled value is integer means that the exponent after scaling must be >= 0.
# For U_ij: given exponent e_U, we need e_U - l_i >= 0 => l_i <= e_U.
# For V_ij: given exponent e_V, we need e_V + l_i >= 0 => l_i >= -e_V.
# For b_i: given exponent e_b, we need e_b - l_i >= 0 => l_i <= e_b.
# For W_ij: given exponent e_W, we need e_W + l_j - l_i >= 0 => l_i - l_j <= e_W.

# Additionally, we want the resulting integers to be small. We can try to set l_i to satisfy these constraints with l_i as close to 0 as possible.

# Let's extract all constraints.
units = 48
l_min = [None]*units  # lower bound
l_max = [None]*units  # upper bound

# First, from U, b, V we get bounds per unit.
for i in range(units):
    # U row i
    for k in range(3):
        val = U[i,k]
        if val != 0:
            s, m, e = factor_pow2(val)
            # need l_i <= e
            if l_max[i] is None or e < l_max[i]:
                l_max[i] = e
    # b_i
    val = b[i]
    if val != 0:
        s, m, e = factor_pow2(val)
        if l_max[i] is None or e < l_max[i]:
            l_max[i] = e
    # V column i (all rows)
    for j in range(4):
        val = V[j,i]
        if val != 0:
            s, m, e = factor_pow2(val)
            # need l_i >= -e  => l_i >= -e
            if l_min[i] is None or -e > l_min[i]:
                l_min[i] = -e

print("Initial bounds from U,b,V:")
for i in range(units):
    print(f" unit {i:2d}: min l = {l_min[i] if l_min[i] is not None else '?'}, max l = {l_max[i] if l_max[i] is not None else '?'}")
