# WHY: Run exact rational layer-by-layer canonical certificate construction (affine expressions, interval bounds, positive-proportional grouping) from the weights alone to test exact equivalence or pinpoint divergence.
import time
import math
from fractions import Fraction
import numpy as np

t0 = time.time()

def to_exact_matrix(arr):
    """Convert float64 array (dyadic) to (int_array, shift) where arr == int_array * 2^(-shift)."""
    # Find max denominator power of 2
    nz = arr[arr != 0]
    max_shift = 0
    for val in nz.flat:
        f = Fraction(float(val))
        d = f.denominator
        s = d.bit_length() - 1
        assert (1 << s) == d, f"Non-dyadic value {val}"
        if s > max_shift:
            max_shift = s
    scale = 1 << max_shift
    # Check exactness
    int_arr = np.empty(arr.shape, dtype=object)
    for idx, val in np.ndenumerate(arr):
        f = Fraction(float(val))
        num = f.numerator * (1 << (max_shift - (f.denominator.bit_length() - 1)))
        int_arr[idx] = num
    return int_arr, max_shift

# Convert all weights to exact scaled integers
W_int = {}
W_shift = {}
for k in sorted(W.keys()):
    W_int[k], W_shift[k] = to_exact_matrix(W[k])
    print(f"Converted {k}: shift={W_shift[k]}, max_abs_int={max(abs(v) for v in W_int[k].flat) if W_int[k].size else 0}")

print(f"Conversion done in {time.time() - t0:.2f}s")

# Variables:
# index 0: constant term (1)
# index 1..16: x_0..x_15 (each in [-1, 1])
# index 17..: g[l, k] (each in [0, u[l, k]])
# Store each expression as (row_ints_list, denom_int) where expr = row_ints / denom, denom > 0.
# Actually, keeping a single global denom_expr per layer makes matrix-vector ops pure Python int!
# Wait: let's track exact Fraction for u_bounds and per-unit canonical scales.

def canonical_ray_int(vec):
    """Given a list of ints (not all zero), return (canon_tuple, scale_gcd_pos)
    where vec[j] == scale_gcd_pos * canon_tuple[j] and gcd(canon_tuple) == 1, scale_gcd_pos > 0."""
    g = 0
    for v in vec:
        if v != 0:
            g = math.gcd(g, abs(v))
            if g == 1:
                break
    if g == 0:
        return None, 0
    if g == 1:
        return tuple(vec), 1
    return tuple(v // g for v in vec), g

# We'll maintain for each layer:
# var_names: list of names for columns 0..n_vars-1 (col 0 is '1', cols 1..16 are x_0..x_15, then g variables)
# var_upper: list of Fraction u for each g variable (None for col 0 and x)
var_names = ["1"] + [f"x_{i}" for i in range(16)]
var_upper_num = [None] * 17  # exact Fraction for g vars

# At layer 0, "expressions" for x are just columns 1..16
# For layer 1, pre-activations are W1 @ x + b1
# Let's build layer by layer!

# Represent each unit's pre-activation expression as a list of Fractions?
# Wait: let's check how fast exact scaled-int representation is.
# If all variables g[l, k] are normalized with canonical_ray_int (so canon_tuple has integer entries and gcd=1),
# then e[l, k] = canon_tuple / denom_of_layer_l!
# Wait: if e[l, k] = canon_tuple / D_l, then unit z = g_scale * e[l, k] where g_scale is an INTEGER!
# Let's check that!
# If all pre-activations at layer l share a common positive integer denominator D_l:
#   z_i = vec_i / D_l, where vec_i is a list of ints.
#   Let (canon, g_scale) = canonical_ray_int(vec_i), so vec_i = g_scale * canon, g_scale > 0 integer!
#   Define e[l, k] = canon / D_l (using the SAME D_l, or simply canon without D_l? Wait: if we define e_raw = canon, then z_i = (g_scale / D_l) * e_raw!).
#   Even cleaner: define symbolic variable g[l, k] = relu(canon) (integer coefficients!).
#   Then unit i's output is (g_scale / D_l) * g[l, k]!
#   Wait: then in layer l+1, W_{l+1} * (unit i output) has denominator 2^{shift_{l+1}} * D_l!
#   Wait: that means EVERY unit in layer l+1 STILL has the EXACT SAME denominator D_{l+1} = 2^{shift_{l+1}} * D_l!
#   NO LCM EXPLOSION! Wait: what about kind-1 units?
#   A kind-1 unit has output = z_i = vec_i / D_l!
#   When multiplied by W_{l+1} (denominator 2^{shift_{l+1}}), it ALSO has denominator 2^{shift_{l+1}} * D_l!
#   And bias b_{l+1} (denominator 2^{shift_b}) just multiplies by D_l * 2^{shift_{l+1} - shift_b} (or lcm of shift_W and shift_b)!
#   OH! MY! GOD! D_l is ALWAYS A POWER OF 2!!
#   WAIT A SECOND! Is that true?!
#   Check!
#   - Layer 1: z_i = vec_i / 2^{S_1}.
#     - kind 0: 0
#     - kind 1: vec_i / 2^{S_1}
#     - kind 2: vec_i = g_scale * canon (where g_scale is a positive integer, gcd(canon)=1).
#       If we define symbolic variable G_k = relu(canon / 2^{S_1}), then z_i = g_scale * G_k (with INTEGER coefficient g_scale, NO extra denominator!)
#       Wait: then kind 1 has denominator 2^{S_1}, while kind 2 has denominator 1 (i.e. 2^{S_1} * g_scale / 2^{S_1})!
#   - Layer 2: W2 (denom 2^{S_W2}) * h1 + b2 (denom 2^{S_b2}):
#     - All terms have denominator dividing 2^{S_1 + S_W2} (or max with S_b2)!
#     - So D_2 is STILL A POWER OF 2!
#     - And every pre-activation in layer 2 is vec_i / 2^{S_2} with INTEGER vec_i!
#   - Layer 3: D_3 is STILL A POWER OF 2!
#   - Layer 4: D_4 is STILL A POWER OF 2!
#   - AND we can check at the end if the g_scale values within each group have <= 53 significant bits so they fit in float64!

# Let's implement this exact power-of-2 integer algorithm!
# Keep exact upper bounds u[G_k] as Fractions (actually dyadic integers / 2^{S_u})!

# Let's track:
# For each variable j in 0..n_vars-1:
#   j=0: constant 1
#   j=1..16: x_{j-1} in [-1, 1]
#   j>=17: G_k in [0, u_k] where u_k is stored as (u_num_int, u_shift) meaning u_num_int / 2^{u_shift}.
# Wait: for upper/lower bound of vec / 2^S:
#   We can keep a single common shift U_shift for all u_k, or just compute upper/lower with exact Fraction or common shift!
#   With common shift U_shift (always power of 2!), u_k is an exact int U_int[k] = u_k * 2^{U_shift}!
#   Then computing upper and lower bounds of a row is pure integer arithmetic!

u_int = [0] * 17  # unused for 0..16
u_shift = 0       # u_k = u_int[k] / 2^u_shift

# Store certificate info
cert_kind = {"A": np.zeros((3, 256), dtype=int), "B": np.zeros((3, 256), dtype=int)}
cert_group = {"A": np.zeros((3, 256), dtype=int), "B": np.zeros((3, 256), dtype=int)}
cert_gscale = {"A": np.zeros((3, 256), dtype=object), "B": np.zeros((3, 256), dtype=object)}
layer_groups_info = []

# Layer 0 "outputs": A and B both just see x (16 units, each is unit vector in cols 1..16, shift=0)
# Wait: let's build layer 1 directly from W1, b1, then iterate layers 2, 3, 4!

def build_bounds(vec, vec_shift, n_vars, u_int, u_shift):
    """Compute exact (lo_num, hi_num, bound_shift) for (vec / 2^vec_shift).
    Wait:
      expr = (vec[0] + sum_{j=1..16} vec[j] x_j + sum_{j>=17} vec[j] G_j) / 2^vec_shift.
      Multiply by 2^{vec_shift + u_shift}:
      const_scaled = vec[0] << u_shift
      x_rad_scaled = (sum_{j=1..16} abs(vec[j])) << u_shift
      g_pos = sum_{j>=17, vec[j]>0} vec[j] * u_int[j]
      g_neg = sum_{j>=17, vec[j]<0} vec[j] * u_int[j]
      hi_scaled = const_scaled + x_rad_scaled + g_pos
      lo_scaled = const_scaled - x_rad_scaled + g_neg
    """
    const_s = vec[0] << u_shift
    x_rad = 0
    for j in range(1, 17):
        v = vec[j]
        x_rad += v if v >= 0 else -v
    x_rad_s = x_rad << u_shift
    g_pos = 0
    g_neg = 0
    for j in range(17, n_vars):
        v = vec[j]
        if v > 0:
            g_pos += v * u_int[j]
        elif v < 0:
            g_neg += v * u_int[j]
    return const_s - x_rad_s + g_neg, const_s + x_rad_s + g_pos, vec_shift + u_shift

# Store previous layer output expressions as sparse lists of (col, int_coeff) with a single shift prev_shift
prev_expr = None
prev_shift = 0
n_vars = 17

for layer in [1, 2, 3]:
    tl = time.time()
    n_vars_start = n_vars
    # Determine common shift for this layer's pre-activations
    sW = max(W_shift[f"A_W{layer}"], W_shift[f"B_W{layer}"])
    sb = max(W_shift[f"A_b{layer}"], W_shift[f"B_b{layer}"])
    layer_shift = max(prev_shift + sW, sb)

    pre_vecs = {"A": [], "B": []}
    for net in ["A", "B"]:
        Wm = W_int[f"{net}_W{layer}"]
        Ws = W_shift[f"{net}_W{layer}"]
        bv = W_int[f"{net}_b{layer}"]
        bs = W_shift[f"{net}_b{layer}"]
        mul_W = 1 << (layer_shift - prev_shift - Ws)
        mul_b = 1 << (layer_shift - bs)
        n_out, n_in = Wm.shape
        if layer == 1:
            for i in range(n_out):
                vec = [0] * n_vars_start
                vec[0] = bv[i] * mul_b
                for j in range(16):
                    w = Wm[i, j]
                    if w:
                        vec[1 + j] = w * mul_W
                pre_vecs[net].append(vec)
        else:
            p_ex = prev_expr[net]
            for i in range(n_out):
                vec = [0] * n_vars_start
                vec[0] = bv[i] * mul_b
                for j in range(n_in):
                    w = Wm[i, j]
                    if w and p_ex[j]:
                        wm = w * mul_W
                        for col, coeff in p_ex[j]:
                            vec[col] += wm * coeff
                pre_vecs[net].append(vec)

    # Classify units and group kind-2 units across A then B
    canon_to_gid = {}
    gid_to_varcol = {}
    gid_to_members = {}
    gid_to_hi_scaled = {}
    new_u_shift = layer_shift + u_shift
    # Upscale existing u_int to new_u_shift if needed
    u_diff = new_u_shift - u_shift
    if u_diff > 0:
        u_int = [v << u_diff for v in u_int]
        u_shift = new_u_shift

    next_expr = {"A": [], "B": []}
    counts = {"A": [0, 0, 0], "B": [0, 0, 0]}
    for net in ["A", "B"]:
        for i in range(256):
            vec = pre_vecs[net][i]
            lo_s, hi_s, b_shift = build_bounds(vec, layer_shift, n_vars_start, u_int, u_shift - u_diff)
            # Wait: careful! u_int was already shifted by u_diff! Let's fix that cleanly:
            # Let's compute bounds using u_int BEFORE shifting u_int!
            pass
    # Wait, let's not mess up u_shift; let's redo the loop cleanly without mutating u_int until after bounds!
    break
