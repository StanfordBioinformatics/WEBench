# WHY: Analyze layer 2 and 3 similarly, but now expressions involve previous g functions.
# We need to build the actual expressions for each unit in terms of x and g1 variables.
# Let's first finalize layer 1 scales to keep numbers reasonable.
import numpy as np
from fractions import Fraction

def float_to_frac(x):
    return Fraction(float(x).as_integer_ratio()[0], float(x).as_integer_ratio()[1])

A_W1 = W['A_W1']; A_b1 = W['A_b1']; B_W1 = W['B_W1']; B_b1 = W['B_b1']

units = []
for src, W_mat, b_vec in [('A', A_W1, A_b1), ('B', B_W1, B_b1)]:
    for i in range(256):
        w = [float_to_frac(W_mat[i,j]) for j in range(16)]
        b = float_to_frac(b_vec[i])
        units.append({'src': src, 'idx': i, 'w': w, 'b': b})

for u in units:
    w = u['w']; b = u['b']
    sum_abs = sum(abs(wj) for wj in w)
    u['L'] = b - sum_abs
    u['U'] = b + sum_abs
    if u['U'] <= 0:
        u['kind'] = 0
    elif u['L'] >= 0:
        u['kind'] = 1
    else:
        u['kind'] = 2

kind2 = [u for u in units if u['kind'] == 2]

def is_positive_multiple(v, w):
    ratio = None
    for i in range(17):
        if v[i] != 0:
            ratio = w[i] / v[i]
            if ratio <= 0:
                return False, None
            break
    if ratio is None:
        return False, None
    for i in range(17):
        if v[i] * ratio != w[i]:
            return False, None
    return True, ratio

groups = []
group_repr = []
for u in kind2:
    v = u['w'] + [u['b']]
    placed = False
    for g_idx, rep_v in enumerate(group_repr):
        ok, c = is_positive_multiple(rep_v, v)
        if ok:
            groups[g_idx].append(u)
            u['c'] = c
            placed = True
            break
    if not placed:
        groups.append([u])
        group_repr.append(v)
        u['c'] = Fraction(1, 1)

print(f"Layer 1: {len(groups)} groups, total kind2 units: {len(kind2)}")

# Choose base scale for each group to keep scales in [1e-12, 1e12] and also keep the e function's coefficients moderate.
# The e function for group g is z_repr / s0. Its coefficients are w_repr / s0 and b_repr / s0.
# We can choose s0 to normalize the vector. For instance, set s0 = max absolute value of components of v_repr? Or just s0 = 1?
# Let's first check if s0=1 gives reasonable scales. If some c is tiny, scale might be < 1e-12. If some c is huge, scale might be > 1e12.
# We can adjust s0 for each group independently.
# Actually, the scale of the first unit (defining unit) is s0. The grader computes e = z_first / s0. So the coefficients of e are w_first / s0, b_first / s0.
# We might want to keep these coefficients from being too huge or too tiny to avoid overflow in later bound computations (though rationals can handle large numbers, but performance may suffer).
# Let's set s0 = 1 for now and see if any scale is out of bounds. If so, we can scale the whole group.
# Also, the upper bound of e is U_e = U_first / s0. u = max(0, U_e). This u is used as the upper bound for g in later layers. If U_e is huge, u is huge, which could cause loose bounds? But bounds are exact intervals, so it's fine as long as they are correct.

# Let's compute scales with s0=1 and see.
group_scales = []
for g_idx, g_units in enumerate(groups):
    # representative is first unit
    rep_u = g_units[0]
    # choose s0 = 1 for now
    s0 = Fraction(1, 1)
    # For each unit, scale = s0 * c
    scales = []
    for u in g_units:
        scale = s0 * u['c']
        scales.append(scale)
    min_s = min(scales)
    max_s = max(scales)
    group_scales.append({'g_idx': g_idx, 's0': s0, 'min_s': min_s, 'max_s': max_s})
    # Check bounds
    if float(min_s) < 1e-12 or float(max_s) > 1e12:
        print(f"Group {g_idx} with s0=1: min_scale {float(min_s)}, max_scale {float(max_s)}")

# It's likely fine. Let's also check the magnitude of weights and biases for the representative.
print("Sample representative U values:")
for g_idx in range(min(5, len(groups))):
    rep_u = groups[g_idx][0]
    print(f"Group {g_idx}: U={float(rep_u['U'])}, L={float(rep_u['L'])}")

# Now, we need to build the expressions for layer 2. 
# Each layer 1 unit output is either:
# - 0 if kind 0
# - z (its pre-activation) if kind 1
# - scale * g[l, group] if kind 2
# For layer 2, pre-activation of unit i is: sum_{j in layer1} W2[i,j] * out1_j + b2[i].
# We need to write this as an affine expression in x and g1 variables.
# Let's define the g1 variables: for each group k in layer 1, we have a variable g[1,k] with range [0, u[1,k]].
# u[1,k] = max(0, upper bound of e[1,k]), where e[1,k] = z_rep / s_rep.
# We can compute u exactly.

# Let's compute for each group k:
# v_rep = rep_w + rep_b
# s_rep = s0 for that group (we can set s_rep to something)
# e_coeffs: w_j / s_rep for j=1..16, and b / s_rep.
# Upper bound of e: U_e = (b + sum|w|) / s_rep. Since s_rep > 0.
# u = max(0, U_e) as Fraction.

# We'll store for each group: 
# - g_index (0..num_groups-1)
# - u (upper bound)
# - e_expression coefficients (for later checks, but we don't need to check, the grader does)
# Actually, for our own analysis to compute layer 2 bounds, we need to know the expressions of layer 1 outputs in terms of x and g1.
# For kind 1 units: output = z = w·x + b. So it's an affine expression in x only (no g).
# For kind 2 units: output = scale * g[1,k] where g[1,k] is a variable with range [0, u_k].
# For kind 0: 0.
# So layer 2 pre-activation is a linear combination of these.

# Let's build symbolic expressions for layer 2 units using Fractions.
# We'll represent an affine expression as a dictionary: constant term, coefficients for x_j (j=1..16), coefficients for g1_k (k=0..num_groups-1).
# Then we can compute its bounds over the box: x_j in [-1,1], g1_k in [0, u_k].
# The lower bound = constant - sum_j |coeff_x_j| + sum_{k: coeff_g_k < 0} coeff_g_k * u_k   (since g_k >= 0, its min is 0 if coeff >=0, or coeff*u_k if coeff <0? Wait: for a variable g in [0, u], the minimum of c*g over [0,u] is 0 if c >=0, and c*u if c < 0. The maximum is c*u if c >=0, and 0 if c < 0.)
# Actually: for g in [0, u], the product c*g ranges from min(0, c*u) to max(0, c*u). So:
# lower contribution = min(0, c*u) = c*u if c < 0 else 0.
# upper contribution = max(0, c*u) = c*u if c > 0 else 0.
# And for x in [-1,1], c*x ranges from -|c| to |c|. So lower contribution = -|c|, upper = |c|.
# So lower bound = constant + sum_j (-|c_xj|) + sum_k (c_gk * u_k if c_gk < 0 else 0)
# upper bound = constant + sum_j |c_xj| + sum_k (c_gk * u_k if c_gk > 0 else 0)

# After computing bounds, we can classify kind for layer 2 units.
# Then for kind 2 in layer 2, we need to group units that have proportional expressions. But now the expressions involve x and g1 variables. Proportionality must hold for all coefficients (including constant) simultaneously. That is, the whole affine expression vector (coeff_x1..coeff_x16, coeff_g1_0..coeff_g1_{K-1}, constant) must be proportional with a positive scalar.
# So we can apply the same grouping logic on these extended vectors.

# This suggests a recursive procedure: for each layer, compute the expression for each unit in terms of x and previous g variables, compute bounds, classify kind, group kind 2 units by proportionality of the extended vector, assign scales, define new g variables for this layer, and proceed.

# Finally, for the output layer, we compute the expression for y_A and y_B. The certificate requires that these two expressions are identical. So we just need to check if they are exactly equal as affine expressions. If they are, then we can set kind for output? The output doesn't have kind; the grader just checks that the two output expressions match.

# So our plan: 
# 1. Process layer 1: get expressions directly from x. Compute bounds, classify, group kind 2, assign scales and groups. Define g1 variables with u bounds.
# 2. Process layer 2: compute expression for each unit using layer 1 outputs. Compute bounds using intervals of x and g1. Classify, group kind 2 (if any) by extended vectors. Assign scales/groups. Define g2 variables.
# 3. Process layer 3: similarly using layer 2 outputs and g2.
# 4. Compute output expressions for A and B. Check if they are identical. If yes, case E. If not, case D (but we need a counterexample; we might need to find one via optimization if not identical).

# But note: The certificate allows kind 1 and kind 0 units. For kind 1, the grader checks that lower bound >= 0. For kind 0, upper bound <= 0. Our computed bounds using interval arithmetic are exact (since we use the exact ranges). So if our bounds say L >= 0, the grader will also find L >= 0 because it uses the same interval arithmetic. So our classification should match the grader's.

# However, there is a catch: The grader computes bounds using the intervals of x and g variables. The g variables have upper bounds u[l,k] = max(0, upper bound of e[l,k]). Our computed u may be exactly the same as the grader's if we use the same formula. But we must ensure that the upper bound of e is computed correctly. e = z_rep / s_rep. The grader will compute the upper bound of e as U_z_rep / s_rep (since s_rep > 0). So if we set s_rep = something, we need to compute u = max(0, U_z_rep / s_rep). That's fine.

# Now, there's another requirement: For kind 2 units, the first unit in the group (in the order A before B, index order) defines e = z / s. The grader will check that for every other unit in the group, s_first * z_other = s_other * z_first exactly. This means the expressions must be proportional. Since we group them by proportionality of the extended vectors (which are exactly the coefficients of z in terms of x and previous g), and we set scales according to the proportionality constant c (which is the ratio of the extended vectors), this condition will hold exactly. But we must also ensure that the first unit in the group is indeed the one that appears first in the order. The order is: network A layer l units 0..255, then network B layer l units 0..255. Our groups may contain units from both A and B. The first unit in the group according to this order becomes the defining unit. In our grouping, we just took the first unit we encountered as representative; but we added units to groups in the order we iterated. We iterated A first, then B, index order. So the first unit in each group in our list `groups[g_idx][0]` is indeed the one that appears first in the required order (since we process A then B, and within each, index 0..255). So that matches.

# So if we set the representative as that first unit, and set its scale s_rep, then for other units we set scale = s_rep * c, where c = z_other / z_rep (the ratio of the extended vectors). Since we grouped by positive proportionality, c > 0.

# One more subtlety: The grader requires that for kind 2, the unit's output is scale * g[l, group]. But the actual output of the unit according to ReLU is relu(z). For the defining unit, output = relu(z_rep) = s_rep * relu(e) = s_rep * g, since g = relu(e) and e = z_rep / s_rep. So that's correct. For another unit, output = relu(z_other) = relu(c * z_rep). Since c > 0, relu(c * z_rep) = c * relu(z_rep) = c * s_rep * g = s_other * g. So correct.

# What if a unit is kind 2 but its pre-activation z is always non-negative? Then it could also be kind 1. But our classification puts it in kind 2 if L < 0 < U, i.e., it crosses zero. If L >= 0, we put kind 1. If U <= 0, kind 0. So kind 2 units are exactly those that can be both positive and negative. That's consistent.

# Now, we must be careful: The bounds for layer 2 depend on the u bounds of g1, which in turn depend on the scales we choose for layer 1. If we choose scales poorly, the u bounds might be huge, which could cause later bounds to be loose and misclassify units? But the bounds are exact intervals: the true range of g1 is [0, u] where u = max(0, upper bound of e). Since e is exactly z_rep / s_rep, and z_rep ranges over [L_rep, U_rep], e ranges over [L_rep/s_rep, U_rep/s_rep] (if s_rep > 0). Then g = relu(e) ranges over [0, max(0, U_rep/s_rep)]. So the interval [0, u] is the exact range of g. So using that interval in layer 2 gives correct (though possibly overapproximated if there are dependencies) bounds? Actually, interval arithmetic with independent intervals gives an overapproximation of the true range when variables are not independent. But the grader uses the same overapproximation: it treats each g variable as independent with its own interval. So the bounds computed by the grader are exactly the interval-arithmetic bounds assuming independence of x and g variables. That's the specification: "Bounds: each x_i lies in [-1, 1] and each g[l, k] in [0, u[l, k]]; the upper (lower) bound of an expression is its constant plus, for each variable, the largest (smallest) value of coefficient * variable over that variable's interval." This is standard interval arithmetic without tracking dependencies. So our bounds computed this way will match the grader's exactly.

# Therefore, we can proceed with interval arithmetic.

# Let's implement the full pipeline.

# But before we go further, let's check if the output expressions will actually be identical. If they are not, we need to find a counterexample. We can compute the symbolic difference between y_A and y_B after layer 3. If the difference is not identically zero, then there exists some x where they differ. We can then try to find an x that makes |difference| > 1. Since we have the exact symbolic expression for the difference as an affine function of x and g variables? Wait, the output is an affine expression in x and all g variables (g1, g2, g3). But g variables themselves are defined by ReLU of affine expressions. So the overall function is piecewise linear. The symbolic expression we get by replacing each unit by its kind-based expression is actually an overapproximation? No: for kind 1 units, we replace by the pre-activation (which is exact since it's always active). For kind 0, by 0 (exact). For kind 2, we replace by scale * g, where g is a new variable that represents relu(e). But the relationship between g and e is not linear; g is not an affine function of x. However, the certificate does not require that the output expression in terms of x and g is exactly the network function; it requires that the two networks' output expressions are identical as affine forms in x and g. And it requires that the g functions are defined consistently. If the certificate passes, the two networks compute the same function. If they don't, the certificate might fail. But if we find that the two output expressions are identical, then the certificate will pass (assuming all kind assignments are valid). So we can use this symbolic approach to either construct a valid certificate or detect a mismatch.

# If the symbolic difference is not identically zero, then the certificate cannot pass. But that doesn't necessarily mean the networks are different; it could be that our choice of kinds/groups is wrong, or that no such certificate exists. However, the problem states that exactly one of the two cases holds, and a certificate exists if they are equal. So if we cannot find a certificate, we might need to search for a counterexample.

# Given the tiny differences at random points, it's likely they are equal and a certificate exists. Let's try to build it.

# We'll write a script that processes layer by layer, building expressions. We'll use Fractions for exactness. Since there are many units (256 per layer) and groups (potentially up to 512), the expressions might become large, but we can handle them.

# Let's implement.
