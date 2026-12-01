# WHY: The previous block may have taken too long or had errors. Let's write a more optimized version.
# We'll avoid deep Fraction hierarchies by keeping numbers as integers with a common denominator as much as possible.
# Actually, we can use Python's integers and only convert to Fraction when necessary for bounds and grouping.
# Let's redo the pipeline more efficiently.

import numpy as np
from fractions import Fraction as Frac
import math
import sys

# Load arrays
arrays = {k: W[k] for k in W.keys()}
max_denom = 1
for arr in arrays.values():
    for val in arr.flatten():
        if val == 0: continue
        n, d = float(val).as_integer_ratio()
        if d > max_denom: max_denom = d
M = max_denom
print(f"M = {M}, log2 = {math.log2(M)}")

def to_int(val):
    if val == 0: return 0
    n, d = float(val).as_integer_ratio()
    return n * (M // d)

def mat_to_int(mat): return [[to_int(mat[i,j]) for j in range(mat.shape[1])] for i in range(mat.shape[0])]
def vec_to_int(vec): return [to_int(vec[i]) for i in range(vec.shape[0])]

A_W1_i = mat_to_int(arrays['A_W1']); A_b1_i = vec_to_int(arrays['A_b1'])
A_W2_i = mat_to_int(arrays['A_W2']); A_b2_i = vec_to_int(arrays['A_b2'])
A_W3_i = mat_to_int(arrays['A_W3']); A_b3_i = vec_to_int(arrays['A_b3'])
A_W4_i = mat_to_int(arrays['A_W4']); A_b4_i = vec_to_int(arrays['A_b4'])
B_W1_i = mat_to_int(arrays['B_W1']); B_b1_i = vec_to_int(arrays['B_b1'])
B_W2_i = mat_to_int(arrays['B_W2']); B_b2_i = vec_to_int(arrays['B_b2'])
B_W3_i = mat_to_int(arrays['B_W3']); B_b3_i = vec_to_int(arrays['B_b3'])
B_W4_i = mat_to_int(arrays['B_W4']); B_b4_i = vec_to_int(arrays['B_b4'])

# We'll work with integer expressions scaled by M, but for grouping we need exact rationals.
# Let's store expressions as integer vectors (scaled) and keep track of the denominator for the whole expression.
# For layer 1, the pre-activation integer expression is z_int = w_int·x + b_int.
# Its actual value is z = z_int / M.
# For grouping, we need to check if two units have proportional z expressions. Since z = (1/M) * z_int, proportionality of z is equivalent to proportionality of z_int.
# So we can group using the integer vectors directly (as we did). Good.

# For layer 2, pre-activation is z2 = (1/M) * (sum W2_int * out1_actual * M + b2_int). But out1_actual is not always (1/M) * something; for kind 2, out1_actual = scale * g1. scale is a rational. So z2_int expression would involve rational coefficients. To keep things integral, we can multiply the entire layer 2 expression by a common denominator to clear fractions. That denominator will be M times the LCM of all scale denominators. This could blow up.

# Alternative: we can perform all operations with Fractions but limit the number of g variables. The number of g variables is K1, K2, K3. If these are small, the expressions are manageable.

# Let's first see the values of K1, K2, K3 from a quick run of the previous logic. Since we can't run two blocks at once, we need to rely on the output of the previous block. But we haven't seen it. Let's run a simpler block to just compute K1 and maybe K2 without building full expressions.

# Actually, let's just run the previous large block but with some optimizations: we can use Fraction but avoid deep recursion by periodically simplifying. Python's Fraction automatically reduces, so it's okay.

# The previous block might have a bug: in combine_linear, we used `expr['g1']` but for layer 2 we passed `exprs_in` which are layer 1 outputs with key 'g1'. That's correct. But for layer 3 combine, we need to handle both 'g1' and 'g2'. That's done.

# Let's run a quick block to just compute K1 and see if it's small.
