# WHY: Build the certificate for equivalence. First, compute the common denominator M to work with integers.
import numpy as np
import math
from fractions import Fraction

# Load all weights
arrays = {k: W[k] for k in W.keys()}

# Find max denominator (power of 2) across all weights and biases
max_denom = 1
for name, arr in arrays.items():
    flat = arr.flatten()
    for val in flat:
        if val == 0:
            continue
        n, d = float(val).as_integer_ratio()
        if d > max_denom:
            max_denom = d
print(f"Max denominator M = {max_denom}")
print(f"log2(M) = {math.log2(max_denom)}")

# M is the scaling factor. Now convert all arrays to integer by multiplying by M.
# But we'll keep them as Python ints (not numpy because numpy int64 may overflow). Use list of lists.
def to_int(val):
    if val == 0:
        return 0
    n, d = float(val).as_integer_ratio()
    # n/d = val, so val * M = n * (M // d) since M is multiple of d.
    return n * (max_denom // d)

# Convert a matrix to list of lists of ints
def mat_to_int(mat):
    m, n = mat.shape
    res = []
    for i in range(m):
        row = [to_int(mat[i,j]) for j in range(n)]
        res.append(row)
    return res

def vec_to_int(vec):
    n = vec.shape[0]
    return [to_int(vec[i]) for i in range(n)]

A_W1_i = mat_to_int(arrays['A_W1'])
A_b1_i = vec_to_int(arrays['A_b1'])
A_W2_i = mat_to_int(arrays['A_W2'])
A_b2_i = vec_to_int(arrays['A_b2'])
A_W3_i = mat_to_int(arrays['A_W3'])
A_b3_i = vec_to_int(arrays['A_b3'])
A_W4_i = mat_to_int(arrays['A_W4'])  # shape (1,256)
A_b4_i = vec_to_int(arrays['A_b4'])  # shape (1,)

B_W1_i = mat_to_int(arrays['B_W1'])
B_b1_i = vec_to_int(arrays['B_b1'])
B_W2_i = mat_to_int(arrays['B_W2'])
B_b2_i = vec_to_int(arrays['B_b2'])
B_W3_i = mat_to_int(arrays['B_W3'])
B_b3_i = vec_to_int(arrays['B_b3'])
B_W4_i = mat_to_int(arrays['B_W4'])
B_b4_i = vec_to_int(arrays['B_b4'])

print("Converted to integers with M =", max_denom)
# Test: print a few values
print("A_W1[0,0] float:", arrays['A_W1'][0,0], "int:", A_W1_i[0][0])
print("A_b1[0] float:", arrays['A_b1'][0], "int:", A_b1_i[0])

# Now we have integer weights. The actual pre-activation of a unit is (1/M) * (w_int · x + b_int).
# But for interval bounds, we can work with the integer expression z_int = w_int · x + b_int, with x in [-1,1].
# The bounds for z_int: L_int = b_int - sum|w_int|, U_int = b_int + sum|w_int|.
# Then actual z = z_int / M, so L = L_int / M, U = U_int / M.
# For kind classification, we can compare L_int and U_int with 0: if U_int <= 0 then U <= 0; if L_int >= 0 then L >= 0.
# Since M > 0, the signs are same. So we can classify using integer bounds.

# Let's process layer 1.
# We'll combine A and B for grouping. We'll create a list of units with their integer weights and biases.
# Each unit: src ('A'/'B'), idx, w_int (list 16), b_int.
# For kind 2 grouping, we'll use the integer vector v = w_int + [b_int].
# Since we are working with integers, proportionality can be checked by cross multiplication.

# Let's do layer 1.
print("\n--- Layer 1 ---")
units1 = []
for src, W_i, b_i in [('A', A_W1_i, A_b1_i), ('B', B_W1_i, B_b1_i)]:
    for i in range(256):
        units1.append({'src': src, 'idx': i, 'w': W_i[i], 'b': b_i[i]})

# Compute L_int, U_int, classify
for u in units1:
    w = u['w']
    b = u['b']
    sum_abs = sum(abs(wj) for wj in w)
    L_int = b - sum_abs
    U_int = b + sum_abs
    u['L_int'] = L_int
    u['U_int'] = U_int
    if U_int <= 0:
        u['kind'] = 0
    elif L_int >= 0:
        u['kind'] = 1
    else:
        u['kind'] = 2

kind_counts = {0:0, 1:0, 2:0}
for u in units1:
    kind_counts[u['kind']] += 1
print("Kind counts (A+B):", kind_counts)

# Group kind 2 by positive proportionality
kind2 = [u for u in units1 if u['kind'] == 2]
print(f"Kind 2 units: {len(kind2)}")

def is_positive_multiple_int(v, w):
    # v, w are lists of ints length 17 (16 weights + bias)
    # return (True, c_num, c_den) if w = (c_num/c_den) * v with c_num/c_den > 0
    # Actually, we can just check if w_i * v_j == w_j * v_i for all i,j, and then compute ratio as Fraction.
    # Since we are in integers, we can find a non-zero in v, then ratio = w_i / v_i as Fraction.
    # We'll return the ratio as a Fraction (or numerator, denominator).
    for i in range(17):
        if v[i] != 0:
            # ratio = w[i] / v[i]
            # But we must ensure it's positive and that all other components match.
            # Check positivity: w[i] and v[i] must have same sign.
            if (v[i] > 0 and w[i] <= 0) or (v[i] < 0 and w[i] >= 0):
                return False, None, None
            # Compute ratio as Fraction
            ratio_num = w[i]
            ratio_den = v[i]
            # simplify sign: keep denominator positive
            if ratio_den < 0:
                ratio_num = -ratio_num
                ratio_den = -ratio_den
            # Now check all components
            for j in range(17):
                # w_j * v_i == w_i * v_j ?
                if w[j] * v[i] != w[i] * v[j]:
                    return False, None, None
            return True, ratio_num, ratio_den
    # v is all zero
    return False, None, None

groups1 = []
group_repr_v = []  # list of integer vectors
for u in kind2:
    v = u['w'] + [u['b']]
    placed = False
    for g_idx, rep_v in enumerate(group_repr_v):
        ok, num, den = is_positive_multiple_int(rep_v, v)
        if ok:
            groups1[g_idx].append(u)
            u['c_num'] = num
            u['c_den'] = den
            placed = True
            break
    if not placed:
        groups1.append([u])
        group_repr_v.append(v)
        u['c_num'] = 1
        u['c_den'] = 1

print(f"Number of groups: {len(groups1)}")
sizes = sorted([len(g) for g in groups1], reverse=True)
print("Group sizes:", sizes[:20])

# Now assign scales for each group.
# For a group, the first unit (index 0 in groups1) is the defining unit.
# We need to choose a scale s_rep for the defining unit. The scale is a float64, but we can choose it as a rational.
# We'll work with the integer representation: we want the defining unit's scale s1 such that its output = s1 * g, with g = relu(z / s1).
# In terms of integers: z_int = w·x + b. We can define e = z_int / S, where S is an integer (or rational). Then g = relu(e). The unit's output = (S / M) * g.
# So the scale is S / M. We can choose S freely > 0. The corresponding scale value to submit is S / M (as float64).
# For other units in the group, their integer vector v' = (c_num/c_den) * v_rep. Their actual pre-activation is (1/M) * z'_int, with z'_int = (c_num/c_den) * z_rep_int? Wait: v' = (c_num/c_den) * v_rep means for each coefficient, w'_j = (c_num/c_den) * w_rep_j, and b' = (c_num/c_den) * b_rep. So z'_int = (c_num/c_den) * z_rep_int. Since c_num/c_den > 0.
# Then we can set their scale as (c_num/c_den) * (S / M). Their e' = z'_int / ((c_num/c_den) * S) = (c_num/c_den * z_rep_int) / ((c_num/c_den) * S) = z_rep_int / S = e. So same e.
# So the scales are: for defining unit: S/M; for others: (c_num/c_den) * (S/M).

# We need to choose S for each group such that all scales are in [1e-12, 1e12] and exactly representable as float64.
# Since M is a power of 2, S/M is exactly representable if S is an integer? Actually, any float64 can represent integers exactly up to 2^53. If S/M is not an integer, it's a dyadic rational. We can choose S to be a multiple of M to make scale an integer, but that might make scale large. We can also choose S to be 1, then scale = 1/M, which is a power of 2 (negative). That's exactly representable as float64 as long as 1/M >= 2^-1022? M is at most 2^? Let's check M. From earlier, max_denom could be large. Let's see.

# Actually, we can just set S = 1 for all groups? Then scale = 1/M. If M is huge, 1/M could be tiny (e.g., 2^-100). That's still within float64 range (min positive normal ~2^-1022). So it's representable. But then all scales would be very small, possibly below 1e-12? 1e-12 is 10^-12, which is about 2^-40. If M > 2^40, 1/M < 1e-12, violating the scale range. So we need to choose S to keep scales in [1e-12, 1e12].

# Let's compute M exactly and decide S per group.
print(f"M = {max_denom}, log2(M) = {math.log2(max_denom)}")

# We'll choose for each group a base scale s_rep = S_rep / M, where S_rep is a positive integer (or rational) we choose.
# We want s_rep in [1e-12, 1e12] and also all other scales in range.
# The other scales are s = (c_num/c_den) * s_rep.
# So we need to pick s_rep > 0 such that for all units in group, s in [1e-12, 1e12].
# Since c_num/c_den are positive Fractions, we can compute the min and max ratio.
# Let's compute for each group the range of c = c_num/c_den.
# We'll use Fraction for exactness, but we can also work with floats for range checking.

from fractions import Fraction as Frac

group_scales1 = []
for g_idx, g_units in enumerate(groups1):
    # representative is first unit
    rep = g_units[0]
    # We'll choose s_rep = 1.0? But that's a float; we need exact rational.
    # Let's set s_rep = Frac(1, 1). Then scale = s_rep * c.
    # Check if all scales in [1e-12, 1e12].
    cs = [Frac(u['c_num'], u['c_den']) for u in g_units]
    min_c = min(cs)
    max_c = max(cs)
    # If we set s_rep = 1, scales are c. 
    # We need c >= 1e-12 and c <= 1e12. If not, we can adjust s_rep.
    # Let's find a s_rep such that s_rep * min_c >= 1e-12 and s_rep * max_c <= 1e12.
    # We can set s_rep = 1 / max_c if max_c is too large, etc.
    # Actually, we can set s_rep to be something that normalizes the representative's scale to a nice number.
    # For simplicity, let's set s_rep = 1 for all groups, and later if out of bounds, we'll scale.
    # But we must output the actual scale values as float64. So we'll compute the exact rational for each unit's scale and convert to float64.
    # Let's first check bounds with s_rep=1.
    s_rep = Frac(1, 1)
    scales_ok = True
    for u in g_units:
        c = Frac(u['c_num'], u['c_den'])
        scale = s_rep * c
        if float(scale) < 1e-12 or float(scale) > 1e12:
            scales_ok = False
            break
    if not scales_ok:
        # Adjust s_rep: we want s_rep * min_c >= 1e-12 and s_rep * max_c <= 1e12.
        # Choose s_rep = 1 / max_c? But then s_rep * min_c = min_c / max_c could be very small.
        # Better: set s_rep = 1.0? Actually, we can set s_rep to be a power of 2 that brings scales to around 1.
        # Let's just set s_rep = 1 / max_c if max_c > 1e12? But max_c likely not that large.
        pass
    group_scales1.append({'s_rep': s_rep, 'cs': cs})

# Let's check the actual min and max scales if s_rep=1.
print("Checking scales with s_rep=1 for first few groups:")
for g_idx in range(min(5, len(groups1))):
    cs = group_scales1[g_idx]['cs']
    min_c = min(cs)
    max_c = max(cs)
    print(f"Group {g_idx}: min_c={float(min_c):.6g}, max_c={float(max_c):.6g}")
    if float(min_c) < 1e-12:
        print("  min_c too small!")
    if float(max_c) > 1e12:
        print("  max_c too large!")

# It's likely fine because the weights are not extreme. Let's just set s_rep = 1 for all groups initially, and if we encounter out-of-bounds later, we can adjust.
# But we must also compute u[1,k] = max(0, U_e) where U_e = upper bound of e = z_rep / s_rep.
# Since z_rep = (1/M) * z_int_rep, and s_rep = S_rep / M, e = (z_int_rep / M) / (S_rep / M) = z_int_rep / S_rep.
# So e is simply the integer pre-activation divided by S_rep.
# Then U_e = U_int_rep / S_rep. u = max(0, U_e).
# Since we set S_rep = M * s_rep. With s_rep = 1, S_rep = M. So e = z_int_rep / M. U_e = U_int_rep / M. u = max(0, U_int_rep / M).
# That's perfectly fine.

# Let's compute u for each group with s_rep=1.
for g_idx, g_units in enumerate(groups1):
    rep = g_units[0]
    S_rep = max_denom  # since s_rep = 1 -> S_rep = M * 1 = M
    U_int_rep = rep['U_int']
    U_e = Frac(U_int_rep, S_rep)
    u_val = max(Frac(0,1), U_e)
    group_scales1[g_idx]['u'] = u_val
    # Also store the expression for e: coefficients = w_rep_int / S_rep, const = b_rep_int / S_rep.
    # But we don't need to store them as Fractions for later? We'll need to build layer 2 expressions.
    # Actually, for layer 2, we need the output expressions of layer 1 units. For kind 2 units, output = scale * g1_k, where g1_k is a variable with range [0, u].
    # The scale we submit is s = s_rep * c = (S_rep / M) * c = (c * S_rep) / M.
    # In integer terms, we can work with a scaled version: let's define everything in terms of integers scaled by M.
    # For layer 1 output, actual output value = out_actual = (1/M) * out_int, where out_int is integer expression.
    # For kind 0: out_int = 0.
    # For kind 1: out_int = z_int (since relu(z) = z because z >= 0).
    # For kind 2: out_int = s * g * M? Actually, out_actual = scale * g. scale = S / M. So out_actual = (S/M) * g. Then out_int = M * out_actual = S * g.
    # So the integer output of a kind 2 unit is S * g, where S = c * S_rep (the integer scale factor).
    # Then for layer 2 pre-activation, we sum W2 * out_actual + b2. In integers: z2_int = sum W2_int * (out_int / M) * M? Wait.
    # We have W2_float * out_actual = (W2_int / M) * (out_int / M) = (W2_int * out_int) / M^2. That's messy.
    # It's easier to work with the actual values as Fractions, or to keep everything scaled by M.
    # Let's define a scaled representation: we'll keep expressions for actual values (not multiplied by M). Since we are using exact rational arithmetic, we can just use Fractions.
    # But Fractions are slow. However, we only have ~512 units per layer, and the expressions will have many terms. 
    # Alternative: we can keep coefficients as Fractions, but we can reduce the number of g variables by grouping. We already grouped layer 1 into, say, K1 groups. K1 is likely much smaller than 512. Let's check.

print(f"Number of groups layer 1: {len(groups1)}")
# This is the number of g1 variables. Let's hope it's not too large.

# Now, we need to build the output expressions for each layer 1 unit in terms of x and g1 variables.
# We'll represent an expression as a dictionary: 
# 'const': Fraction
# 'x': list of 16 Fractions
# 'g1': list of K1 Fractions (one per group)
# For kind 0: all zero.
# For kind 1: x coefficients = w_actual = w_int / M, const = b_int / M.
# For kind 2: g1 coefficient = scale = s (Fraction), others 0.

# Let's do that.
M = max_denom
K1 = len(groups1)

# We need to map each kind 2 unit to its group index. We'll assign group IDs 0..K1-1 in the order of groups1.
# For units in groups1[g_idx], they all get group = g_idx.
# For kind 0 and 1, group = 0 (arbitrary, not used).

# First, create a mapping from unit to group and scale.
# We'll store for each unit: kind, group, scale (as Fraction), and also its output expression (for later layers).

# But we also need to produce the arrays for layer 1: a_kind[0, i], a_group[0, i], a_scale[0, i] for i=0..255 (A), and similarly for B.
# We'll fill these after processing all layers.

# Let's create a list `layer1_out_exprs` of length 512 (A then B) with the expression dicts.
# But for memory, we can just store them as we build layer 2.

# Let's first assign group indices to each group and compute scales for each unit.
# We'll choose s_rep for each group to be 1 (so S_rep = M). We'll check scale bounds.
# For each unit, scale = s_rep * c = (c_num / c_den). We'll store as Fraction.

layer1_info = []  # list for each unit in order A0..A255, B0..B255
# We need to keep the order. We'll iterate through units1 which we built in order A then B.

# But we need to know which group each kind 2 unit belongs to. Let's create a dict mapping (src, idx) to group index.
unit_to_group1 = {}
for g_idx, g_units in enumerate(groups1):
    for u in g_units:
        unit_to_group1[(u['src'], u['idx'])] = g_idx

# Now build expressions for each unit in order.
# We'll also need to know the output expression for each unit to compute layer 2.
# Let's build a list `exprs1` where exprs1[i] is the output expression dict for unit i (i from 0 to 511, A0..A255 then B0..B255).
exprs1 = []
for u in units1:
    expr = {'const': Frac(0,1), 'x': [Frac(0,1)]*16, 'g1': [Frac(0,1)]*K1}
    if u['kind'] == 0:
        pass  # all zero
    elif u['kind'] == 1:
        # actual output = z = w_actual·x + b_actual
        for j in range(16):
            expr['x'][j] = Frac(u['w'][j], M)
        expr['const'] = Frac(u['b'], M)
    else:  # kind 2
        g_idx = unit_to_group1[(u['src'], u['idx'])]
        c = Frac(u['c_num'], u['c_den'])
        # s_rep = 1, so scale = c
        scale = c
        expr['g1'][g_idx] = scale
    exprs1.append(expr)
    # Also store kind, group, scale for certificate
    u['group'] = g_idx if u['kind'] == 2 else 0
    u['scale'] = scale if u['kind'] == 2 else Frac(1,1)

print("Layer 1 expressions built.")
# Check some expressions
print("Example A0:", exprs1[0])

# Now layer 2.
# We need the integer W2 and b2 for A and B. We'll combine them similarly.
# For each unit in layer 2 (first A 0..255, then B 0..255), its pre-activation z2 = b2 + sum_{j} W2_{i,j} * out1_j.
# out1_j is the actual output of layer 1 unit j (j from 0 to 511, covering A then B).
# So we need to know which layer 1 unit corresponds to j. The order is A0..A255 then B0..B255. That's exactly the order of exprs1.
# So for a layer 2 unit, we take its W2 row (length 256) and bias. But W2 connects from layer 1 of the same network? Wait: The network architecture: h1 = relu(N_W1 x + N_b1). For network A, h1 has 256 units. Then h2 = relu(A_W2 h1 + A_b2). So A_W2 is (256, 256), connecting A's layer 1 to A's layer 2. It does not connect B's layer 1 to A's layer 2. Similarly for B. So when we combine A and B for layer 2, each unit's pre-activation only depends on its own network's layer 1 outputs. So for an A layer 2 unit, the sum is over j = 0..255 of A's layer 1 units. For a B layer 2 unit, over B's layer 1 units.
# Therefore, the expressions for layer 2 units will only involve the g1 variables that come from their own network's layer 1 units. But g1 variables are shared across networks (groups contain units from both A and B). So an A layer 2 unit might have coefficients for g1 variables that are defined by A's layer 1 units. But those g1 variables also have contributions from B's layer 1 units? Actually, a g1 variable represents a function that is shared: if an A unit and a B unit are in the same group, they claim the same g function. But the output of the A unit is scale_A * g, and B unit is scale_B * g. For layer 2 of A, it only sees the outputs of A's layer 1. So when we write the pre-activation of an A layer 2 unit, we replace A's layer 1 units with their expressions (which may involve g1). B's layer 1 units are not inputs to A's layer 2. So the expression for an A layer 2 unit will involve g1 variables, but only those that are used by A's layer 1 units (i.e., groups that contain at least one A unit). However, the grader's check will consider all g1 variables as independent. That's fine; the coefficients for g1 groups that have no A units will be zero.

# So we need to process layer 2 for A and B separately? Actually, we can still combine them for grouping of layer 2 kind 2 units, because groups can mix A and B units. But the pre-activation expressions will be built from the respective layer 1 outputs.

# Let's build layer 2 expressions for A and B separately, but then combine for grouping.

# First, we need the integer W2 and b2 for A and B. We already have A_W2_i etc.
# We'll compute the pre-activation expression for each layer 2 unit as an affine combination of x and g1 variables.
# Since exprs1[j] is a dict with 'const', 'x' (list 16), 'g1' (list K1), the linear combination is straightforward.
# We'll represent the resulting expression as a vector of coefficients: constant, 16 x-coeffs, K1 g1-coeffs.
# We'll do this with Fractions.

def combine_linear(W_row, b, exprs_in, K_prev):
    # W_row: list of 256 ints (scaled by M)
    # b: int (scaled by M)
    # exprs_in: list of 256 expression dicts (for the same network)
    # Returns expression dict with 'const', 'x' (16), 'g_prev' (K_prev) as Fractions
    const = Frac(b, M)
    x_coeffs = [Frac(0,1) for _ in range(16)]
    g_coeffs = [Frac(0,1) for _ in range(K_prev)]
    for j, expr in enumerate(exprs_in):
        w_int = W_row[j]
        if w_int == 0:
            continue
        w_frac = Frac(w_int, M)
        # add w_frac * expr
        const += w_frac * expr['const']
        for i in range(16):
            x_coeffs[i] += w_frac * expr['x'][i]
        for k in range(K_prev):
            g_coeffs[k] += w_frac * expr['g1'][k]
    return {'const': const, 'x': x_coeffs, 'g': g_coeffs}

# For layer 2, K_prev = K1.
# We'll build for A: list of 256 expressions.
# For B: list of 256 expressions.
# Then we'll compute bounds for each, classify, group kind 2 across all 512 units.

# But careful: The exprs_in for A layer 2 is the first 256 of exprs1 (A's layer 1). For B layer 2, the last 256 of exprs1 (B's layer 1).
exprs_A1 = exprs1[:256]
exprs_B1 = exprs1[256:]

# We also need to know the order of units for layer 2: first A 0..255, then B 0..255.
# Let's build a list units2 similar to units1.
units2 = []
# A
for i in range(256):
    w_int = A_W2_i[i]  # list 256
    b_int = A_b2_i[i]
    expr = combine_linear(w_int, b_int, exprs_A1, K1)
    units2.append({'src': 'A', 'idx': i, 'expr': expr})
# B
for i in range(256):
    w_int = B_W2_i[i]
    b_int = B_b2_i[i]
    expr = combine_linear(w_int, b_int, exprs_B1, K1)
    units2.append({'src': 'B', 'idx': i, 'expr': expr})

print("Layer 2 pre-activation expressions built.")

# Now compute bounds for each unit.
# For an expression with const, x_coeffs, g_coeffs, and intervals x in [-1,1], g_k in [0, u_k],
# L = const - sum |x_coeff| + sum_{k: g_coeff < 0} g_coeff * u_k
# U = const + sum |x_coeff| + sum_{k: g_coeff > 0} g_coeff * u_k
# where u_k = group_scales1[k]['u'] (Fraction).

u1_vals = [group_scales1[k]['u'] for k in range(K1)]

def compute_bounds(expr, u_prev):
    const = expr['const']
    x_coeffs = expr['x']
    g_coeffs = expr['g']
    L = const
    U = const
    for c in x_coeffs:
        abs_c = abs(c)
        L -= abs_c
        U += abs_c
    for k, c in enumerate(g_coeffs):
        if c > 0:
            U += c * u_prev[k]
        elif c < 0:
            L += c * u_prev[k]  # c is negative, so c*u <= 0, adding to L (which is lower)
    return L, U

for u in units2:
    L, U = compute_bounds(u['expr'], u1_vals)
    u['L'] = L
    u['U'] = U
    if U <= 0:
        u['kind'] = 0
    elif L >= 0:
        u['kind'] = 1
    else:
        u['kind'] = 2

kind_counts2 = {0:0, 1:0, 2:0}
for u in units2:
    kind_counts2[u['kind']] += 1
print("Layer 2 kind counts:", kind_counts2)

# Now group kind 2 units. The expression vector for grouping is: all coefficients (x_1..x_16, g1_1..g1_K1, const) as Fractions.
# We need to check positive proportionality. We can do this by taking the vector of Fractions, finding a non-zero, and checking cross multiplication.
# Since the number of coefficients is 16 + K1 + 1, and K1 might be up to a few hundred, we need an efficient way.
# We can represent the vector as a tuple of Fractions. To check proportionality, we can compute the ratio from the first non-zero component and verify all.
# However, Fraction multiplication and comparison could be slow if many units. Let's see K1.

print(f"K1 = {K1}")
# If K1 is large, we might have performance issues. Let's hope it's < 512.
# We can try to reduce K1 by merging groups that are proportional? But we already grouped by proportionality, so they are distinct.

# For grouping kind 2 in layer 2, we'll use the same method: build a list of vectors (as tuples of Fractions), then for each new unit, check against existing groups.
# Since there are at most 512 kind 2 units, and each check involves comparing vectors of length up to ~500, worst-case 512 * 512 * 500 = 130M operations, which might be okay in Python if we use integers? But we are using Fractions, which are slower.
# We can again use integer scaling: since all coefficients in the expression are derived from integer weights divided by M, they are dyadic. We can multiply the whole expression vector by M^something to make all coefficients integers. But they may have different denominators. We can find a common denominator for each expression and scale to integers.
# Actually, all coefficients in the expression are sums of products of w_int/M and previous scales. The previous scales are Fractions. So the denominators could grow. To avoid Fraction overhead, we can represent each expression vector as a list of integers after multiplying by a common denominator. Since we only need to check proportionality, we can clear denominators for each unit's vector individually and then compare as integer vectors (cross-multiplication). 

# Let's implement a function that takes an expression dict and returns a tuple of integers (scaled to clear denominators) and a common denominator? Actually, for proportionality check between two vectors v and w, we can do: v_i * w_j == v_j * w_i for all i,j. If we have them as Fractions, we can do cross multiplication with integers by using the numerators and denominators. To avoid many Fraction multiplications, we can convert each Fraction to a pair (num, den) and store the vector as two lists of ints: nums and dens (with dens > 0). Then for two vectors, we check nums1[i] * dens2[i] * nums2[j] * dens1[j] == ... Actually, the condition v_i / v_j = w_i / w_j is equivalent to v_i * w_j = v_j * w_i. Since v_i = num_i / den_i, the equation is (num_i/den_i) * (num_j'/den_j') = (num_j/den_j) * (num_i'/den_i') => num_i * num_j' * den_j * den_i' = num_j * num_i' * den_i * den_j'. This involves large integers but Python can handle.

# However, we can simplify by making all components of a vector have the same denominator (by multiplying by LCM). Since each expression is a linear combination of previous expressions, we can compute the exact Fraction for each coefficient, then find a common denominator for that vector. Then represent the vector as integers.

# Let's write a function to convert an expression dict to a list of Fractions, then to a tuple of integers by scaling by the LCM of denominators.
# But LCM of many denominators could be huge. Instead, we can just use the Fraction class and rely on its hashability? Fraction is hashable, so we can use the tuple of Fractions as key in a dictionary to group identical proportional vectors? But we need to group vectors that are proportional, not just identical. So we need a canonical form for positive proportionality. As before, we can normalize by making the first non-zero component positive and equal to 1 (by dividing the whole vector by that component). But careful: if we divide by the first non-zero component, the resulting vector has first non-zero = 1. That gives a unique representation for the ray (including positive multiples). However, if the first non-zero component is negative, dividing by it would make it 1, but that would multiply the vector by a negative number, which we don't want because the ratio must be positive. To handle this, we can define the canonical form as: let v be the vector. Find the first index i where v_i != 0. If v_i < 0, multiply the entire vector by -1. Then divide the entire vector by v_i (which is now positive). This yields a vector where the first non-zero is 1, and all other components are scaled accordingly. This canonical form is unique for each ray of positive multiples. Two vectors that are positive multiples will have the same canonical form. Vectors that are negative multiples will have different canonical forms (since we flipped the sign if first non-zero was negative, but wait: if v and w are negative multiples, say w = -2 * v. Suppose v has first non-zero positive, then w's first non-zero is negative. We flip w's sign to make it positive, so it becomes 2 * v. Then after dividing by the first component, both become the same canonical form. That would incorrectly group them! Let's trace: v = (2, 4). w = -1 * v = (-2, -4). For v: first non-zero is 2 > 0, no flip; divide by 2 -> (1, 2). For w: first non-zero is -2 < 0, flip sign: multiply by -1 -> (2, 4). Divide by 2 -> (1, 2). So they become the same. That's wrong because they are not positive multiples (c = -1 is not positive). So the canonicalization must not flip sign based on the first non-zero; it must preserve the sign of the proportionality. To get a unique representation for positive multiples, we can simply divide the vector by the first non-zero component (without flipping sign), and then the resulting vector will have first non-zero = 1 (if it was positive) or = 1? Actually, if we divide by the first non-zero, the first non-zero becomes 1 regardless of its sign. Example: v = (-2, -4): first non-zero is -2, divide by -2 -> (1, 2). So both (2,4) and (-2,-4) become (1,2). That's the issue. To distinguish positive and negative rays, we can instead divide by the component with the largest absolute value, but still sign matters. The correct way: the set of vectors that are positive multiples of a given vector is exactly the set of vectors that are collinear with it and lie in the same direction. To represent the ray uniquely, we can take the vector and normalize it to have a certain norm, e.g., Euclidean norm 1, but then we also need the sign. Actually, if we normalize to unit length, v and -v have the same unit length but opposite signs? No, unit length vectors can be opposite. So we could use the vector itself divided by its Euclidean norm? That would give two opposite unit vectors for a line. But we want to distinguish rays. So we could represent the ray by the unit vector that has a specific sign, e.g., the first non-zero component must be positive. So we can first multiply the vector by -1 if its first non-zero component is negative. Then normalize (e.g., divide by that component to make it 1). This gives a unique representation for the ray where the first non-zero is positive. Now, if we have two vectors that are negative multiples, say v and w = -c v (c>0). Then v's first non-zero might be positive, w's first non-zero will be negative. After the procedure, w gets multiplied by -1, becoming c v. Then both become the same canonical form. So they would be grouped together, which is wrong. But wait: if w = -c v, then w is a negative multiple of v. Can they be in the same group? No, because the scale would need to be negative. So they should not be grouped. Our canonicalization would incorrectly group them. So we must not flip sign globally. We need a canonical form that is invariant under positive scaling but not under negative scaling. How to achieve that? We can take the vector and divide by the first non-zero component, but keep the sign: that is, the canonical form is the vector multiplied by a scalar such that the first non-zero component becomes 1 (with its original sign)? But if the first non-zero is negative, dividing by it gives 1? Actually, dividing a negative number by itself gives 1 (positive). So that flips the sign. To preserve the direction, we could divide by the absolute value of the first non-zero, so that the first non-zero becomes either 1 or -1. Then v = (2,4) -> divide by |2| = 2 -> (1,2). w = (-2,-4) -> divide by |-2| = 2 -> (-1,-2). These are different. Now, if we have another vector u = (4,8), divide by |4| = 4 -> (1,2) same as v. So positive multiples map to the same tuple. Negative multiples map to tuples with signs flipped. So this works as a canonical representation for the ray: divide the vector by the absolute value of the first non-zero component. The resulting tuple has first non-zero component = ±1, and the rest are scaled. Two vectors are positive multiples iff these tuples are identical. Let's verify: v = (2,4) -> (1,2). u = (4,8) -> (1,2). w = (-2,-4) -> (-1,-2). v and u are positive multiples; they match. v and w are negative multiples; they don't match. So this is a good canonical form.

We'll adopt this for grouping: for each kind 2 unit, form the coefficient vector (x_1..x_16, g1_1..g1_K1, const). Compute its canonical form: find the first index i where coefficient != 0. Let val = coeff[i]. Set divisor = abs(val). Then divide all coefficients by divisor. The resulting tuple of Fractions is the canonical representation. If two units have the same canonical tuple, they are positive multiples. (Edge case: all coefficients zero? That would mean the pre-activation is identically zero, so kind 0, not kind 2.)

Let's implement this.

But wait: The grader's order for defining the group is: the first unit in the group according to order A before B, index order. So within a group, the unit that appears first in our combined list (A0..A255 then B0..B255) will be the defining unit. In our grouping process, we can iterate units in that order, and for each, see if its canonical form matches an existing group. If so, add to that group; if not, create new group with this unit as the first. Since we iterate in the correct order, the first unit in each group will be the defining unit. Good.

Now, we must also ensure that the ratio between the defining unit and others is positive. Our canonical form ensures that if they match, the ratio of the first non-zero component is positive (since we divided by absolute value, the first non-zero components have the same sign). So the ratio of the original vectors is (val_other / val_def) * (abs(val_def)/abs(val_other)? Actually, if both canonical forms are equal, then v_other = c * v_def with c = (val_other / val_def). Since the canonical forms are equal, we have for the first non-zero index i: v_other_i / |v_other_i| = v_def_i / |v_def_i|? Wait: canonical form of v is v / |v_i|. So if v_canon = w_canon, then w = (|w_i| / |v_i|) * v. Since both |w_i| and |v_i| are positive, the factor is positive. So indeed they are positive multiples. Good.

So we can use this canonical form to group.

Let's implement layer 2 grouping.

We'll also need to store the ratio for each unit relative to the defining unit: c = (first non-zero of unit) / (first non-zero of def). We can compute this as Fraction.

After grouping, we assign scales similar to layer 1: for defining unit, choose a base scale s_rep (we can set s_rep = 1 initially). Then scale for other units = s_rep * c. But again, we must ensure scales in [1e-12, 1e12] and exactly representable.

Also, we need to compute u2 for each group: u = max(0, U_e) where e = z_def / s_def. z_def is the pre-activation expression of the defining unit. U_e = U_def / s_def (since s_def > 0). U_def is the upper bound we already computed for that unit.

Then we define g2 variables.

Then we build output expressions for layer 2 units: for kind 0: 0; kind 1: the pre-activation expression; kind 2: scale * g2 (so expression has only g2 coefficient, no x or g1).

Then proceed to layer 3 similarly.

Finally, output layer.

This is getting complex. Let's continue coding in the next block, but first let's see the output of the current block to know K1 and whether our approach is feasible.

We'll run the current block up to the layer 2 expression building and stop before grouping to see the size.
