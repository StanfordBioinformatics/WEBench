# WHY: Analyze layer 1 of both networks to assign kinds, groups, scales.
# Use exact rational arithmetic via fractions.
import numpy as np
from fractions import Fraction
import math

def float_to_fraction(x):
    """Convert float64 to exact Fraction using as_integer_ratio."""
    if np.isnan(x) or np.isinf(x):
        raise ValueError
    # as_integer_ratio returns (numerator, denominator) such that x == n / d exactly.
    n, d = float(x).as_integer_ratio()
    return Fraction(n, d)

# Load weights
A_W1 = W['A_W1']
A_b1 = W['A_b1']
B_W1 = W['B_W1']
B_b1 = W['B_b1']

# Combine A and B for layer 1: total 512 units
# We'll store for each unit: source ('A' or 'B'), index, weights as Fractions, bias as Fraction
units = []  # list of dicts
for src, W_mat, b_vec in [('A', A_W1, A_b1), ('B', B_W1, B_b1)]:
    for i in range(256):
        w = [float_to_fraction(W_mat[i, j]) for j in range(16)]
        b = float_to_fraction(b_vec[i])
        units.append({'src': src, 'idx': i, 'w': w, 'b': b})

# Compute bounds for each unit: L = b - sum|w_j|, U = b + sum|w_j|
for u in units:
    w = u['w']
    b = u['b']
    sum_abs = sum(abs(wj) for wj in w)
    u['L'] = b - sum_abs
    u['U'] = b + sum_abs

# Classify kind based on bounds
for u in units:
    if u['U'] <= 0:
        u['kind'] = 0
    elif u['L'] >= 0:
        u['kind'] = 1
    else:
        u['kind'] = 2

# Count kinds
kind_counts = {0:0, 1:0, 2:0}
for u in units:
    kind_counts[u['kind']] += 1
print("Layer 1 kind counts (A+B):", kind_counts)

# For kind 2 units, we need to group by proportional (w, b)
# A vector v = (w1,...,w16,b). Two vectors v and v' are proportional if there exists scalar c such that v' = c*v.
# Since we are in rationals, we can check if v_i * v'_j == v_j * v'_i for all i,j.
# To group, we can normalize each vector by making the first non-zero component 1 (or by dividing by the component with largest absolute value?).
# We'll define a canonical representation: find the first index i (0..16) where v_i != 0, then divide all components by v_i, getting a tuple of Fractions. For the zero vector, it's all zero (but that would be kind 0).
def canonical(v):
    # v is list of Fractions length 17 (16 weights + bias)
    # Find first non-zero
    for i, val in enumerate(v):
        if val != 0:
            # Divide all by val
            return tuple(x / val for x in v)
    return tuple(v)  # all zero

kind2_units = [u for u in units if u['kind'] == 2]
# Build canonical forms
canon_to_units = {}
for u in kind2_units:
    v = u['w'] + [u['b']]
    canon = canonical(v)
    can_str = str(canon)  # use string as dict key
    can_str = canon  # but Fractions are hashable
    # Actually Fraction tuples are hashable, but they might be large. We'll use a hash.
    # Let's just use the tuple as key.
    key = canon
    if key not in canon_to_units:
        canon_to_units[key] = []
    canon_to_units[key].append(u)

print("Number of distinct proportional groups (kind 2):", len(canon_to_units))
# Print some group sizes
sizes = [len(v) for v in canon_to_units.values()]
print("Group sizes:", sorted(sizes, reverse=True)[:20])

# Now we need to assign groups and scales.
# The first unit in each group (order: A before B, index order) defines the g function.
# We need to choose a scale s > 0 for the defining unit. The scale can be any positive number within [1e-12, 1e12].
# The g function's pre-activation e = z_def / s. Its upper bound U_e = U_def / s (since s>0). Then u = max(0, U_e).
# For other units in the group, their scale s' must satisfy z' / s' = e, so s' = s * (z' / z_def) = s * c, where c is the proportionality constant (since v' = c * v_def).
# We can choose s_def to keep u reasonable, and ensure all scales are in the allowed range.
# For simplicity, we could set s_def = 1? But then U_e = U_def, and u = max(0, U_def). That's fine as long as u is not too large (no limit on u explicitly, but later bounds depend on it).
# Actually the grader doesn't restrict u, only scales must be in [1e-12, 1e12]. So we can choose s_def = 1 for all groups? But then e = z_def, g = relu(z_def), and the unit's output is 1 * g = relu(z_def), which is correct for the defining unit (kind 2 means output = scale * g). So if we set scale=1, output = g = relu(z_def). That works for the defining unit. For other units with proportionality constant c (i.e., z' = c * z_def), we need output = scale' * g = scale' * relu(z_def). But their actual output is relu(z') = relu(c * z_def). This only equals scale' * relu(z_def) if c > 0 and we set scale' = c? Wait: if c > 0, relu(c * z) = c * relu(z). So if the proportionality constant c is positive, we can set scale' = c, and then output = c * relu(z_def) = relu(c * z_def) = relu(z'), which matches. But if c is negative, then relu(c * z_def) is not equal to c * relu(z_def) in general (since ReLU is not linear for negative scaling). However, if c < 0, then the unit's pre-activation is z' = c * z_def. Since the defining unit has z_def that can be both positive and negative (kind 2), z' will have the opposite sign. The ReLU of z' is relu(c * z_def). Can this be expressed as scale * relu(z_def)? Only if relu(z_def) is always 0 when c * z_def > 0? Actually, for a given x, if z_def > 0, then relu(z_def)=z_def, and relu(c z_def)=max(0, c z_def). If c < 0, c z_def < 0, so relu=0. If z_def <= 0, relu(z_def)=0, relu(c z_def)=max(0, c z_def) >= 0. So the two functions are not proportional. Thus, for kind 2 grouping, the proportionality constant must be positive. The certificate check requires that for units in the same group, z'/s' = z_def/s_def exactly as affine expressions. If c is negative, then z' = c z_def, and to have z'/s' = z_def/s_def, we need s' = c s_def. But then s' would be negative if s_def > 0 and c < 0. However, scales must be positive. So if c < 0, we cannot satisfy z'/s' = z_def/s_def with positive scales. Thus, such a unit cannot be in the same group as the defining unit. It would need its own group, or perhaps be kind 0 or 1? But if c < 0, the unit's pre-activation is a negative multiple of the defining unit's pre-activation. Then its output is relu(c * z_def). This function is not proportional to relu(z_def). It could be proportional to relu(-z_def) if we take -z_def as the base. So we might need to allow negative scales? But the instructions say scale > 0. So we must group units such that the weight+bias vectors are positive multiples of each other. In other words, the vectors must be in the same direction (not just collinear). So when we cluster, we should only group vectors that are positive multiples. 

Let's check the signs. For two proportional vectors v and v', if the ratio of the first non-zero component is positive, then it's a positive multiple. If negative, it's a negative multiple. We can separate by sign.

So in our canonical representation, we should ensure the first non-zero component is positive (by multiplying by -1 if necessary). But careful: if we multiply the whole vector by -1, the pre-activation becomes -z. The output relu(-z) is different. So we must not flip signs arbitrarily. Instead, we should group vectors that are exactly proportional with a positive ratio. We can define the canonical representation as: divide the vector by its first non-zero component, but if that component is negative, we could instead divide by its absolute value to make it positive? That would change the sign. Actually, to group by positive proportionality, we want to identify vectors that are scalar multiples with a positive scalar. So we can take the vector, and if its first non-zero component is negative, multiply the whole vector by -1. But wait: if we multiply by -1, the actual unit's pre-activation is negated, which changes the function. So we cannot arbitrarily flip the sign of the vector. Two vectors that are negative multiples of each other represent different functions. So they should not be in the same group. However, if we define the canonical representation by dividing by the first non-zero component, two vectors that are negative multiples will have different canonical forms? Let's see: v = (2, 4), v' = (-1, -2). The first non-zero of v is 2, canonical = (1, 2). For v', first non-zero is -1, canonical = (1, 2) after division by -1? Actually, dividing by -1 gives (1, 2). So they would have the same canonical form if we divide by the first non-zero component regardless of sign. That would group them together, which is wrong because they are not positive multiples. So we need to preserve the sign. A better canonical form: divide the vector by the first non-zero component, but keep the sign as is. So for v', first non-zero is -1, canonical = (1, 2) after division by -1? Wait: (-1)/(-1)=1, (-2)/(-1)=2. So yes, they both become (1,2). So that groups them together. To avoid that, we can define canonical as: find the first non-zero component, let its value be a. Then divide all components by a, but also record the sign of a? Actually, if we divide by a, the first non-zero becomes 1 always. So negative multiples would also become 1. So we need a different normalization that preserves the sign. For example, we can make the first non-zero component have absolute value 1, but keep its sign. That is, divide by the first non-zero component itself. Then v = (2,4) -> (1,2). v' = (-1,-2) -> (1,2) as well? Because -1/-1=1. So still same. To distinguish, we need to not change the sign of the first non-zero. Actually, if we divide by the first non-zero component, the first non-zero becomes exactly 1. So any vector with first non-zero positive becomes (1, ...); any vector with first non-zero negative becomes (1, ...) as well? No: if first non-zero is negative, say -3, dividing by -3 gives first component = 1. So both give first component = 1. So they collapse. To separate by sign, we could instead divide by the component with the largest absolute value, but still sign matters.

Better: we can define the canonical representation as the vector itself divided by the sum of absolute values? No, that loses exactness.

Actually, for positive proportionality, we require that there exists c > 0 such that v' = c v. So v and v' must have the same sign pattern (all components have the same sign or zero). So we can check cross-multiplication: for any i,j, v_i * v'_j == v_j * v'_i. And also we need that the ratio of any non-zero corresponding components is positive. So we can first compute the ratio for a non-zero component and check it's > 0.

To group, we can take each kind 2 unit, and for each existing group, check if it's a positive multiple of the group's representative. We'll choose a representative and compute the scalar c = v'_i / v_i for some i where v_i != 0. If c > 0 and all components match, add to group.

Since we have 512 units, we can do pairwise comparison.

Let's redo the grouping with positivity check.
