# WHY: Run exact rational layer-by-layer canonical certificate construction (affine expressions, interval bounds, positive-proportional grouping) from the weights alone to test exact equivalence or pinpoint divergence.
import time
import math
from fractions import Fraction
import numpy as np

t0 = time.time()

def to_exact_matrix(arr):
    """Convert float64 array (dyadic) to (int_array, shift) where arr == int_array * 2^(-shift)."""
    nz = arr[arr != 0]
    max_shift = 0
    for val in nz.flat:
        f = Fraction(float(val))
        d = f.denominator
        s = d.bit_length() - 1
        assert (1 << s) == d, f"Non-dyadic value {val}"
        if s > max_shift:
            max_shift = s
    int_arr = np.empty(arr.shape, dtype=object)
    for idx, val in np.ndenumerate(arr):
        f = Fraction(float(val))
        int_arr[idx] = f.numerator << (max_shift - (f.denominator.bit_length() - 1))
    return int_arr, max_shift

W_int = {}
W_shift = {}
for k in sorted(W.keys()):
    W_int[k], W_shift[k] = to_exact_matrix(W[k])

print(f"Converted all weights to exact scaled ints in {time.time() - t0:.2f}s")

def canonical_ray_int(vec):
    """Return (canon_tuple, g_scale) where vec == g_scale * canon_tuple, g_scale > 0 int, gcd(canon_tuple) == 1."""
    g = 0
    for v in vec:
        if v != 0:
            g = math.gcd(g, -v if v < 0 else v)
            if g == 1:
                break
    if g == 0:
        return None, 0
    if g == 1:
        return tuple(vec), 1
    return tuple(v // g for v in vec), g

def build_bounds(vec, vec_shift, n_vars, u_int_cur, u_shift_cur):
    """Exact bounds (lo_num, hi_num, bound_shift) for (vec / 2^vec_shift)."""
    const_s = vec[0] << u_shift_cur
    x_rad = 0
    for j in range(1, 17):
        v = vec[j]
        x_rad += v if v >= 0 else -v
    x_rad_s = x_rad << u_shift_cur
    g_pos = 0
    g_neg = 0
    for j in range(17, n_vars):
        v = vec[j]
        if v > 0:
            g_pos += v * u_int_cur[j]
        elif v < 0:
            g_neg += v * u_int_cur[j]
    return const_s - x_rad_s + g_neg, const_s + x_rad_s + g_pos, vec_shift + u_shift_cur

var_names = ["1"] + [f"x_{i}" for i in range(16)]
# u_int[j] / 2^u_shift is exact upper bound of variable j (for j >= 17)
u_int = [0] * 17
u_shift = 0
n_vars = 17

prev_expr = None
prev_shift = 0

cert_kind = {"A": np.zeros((3, 256), dtype=int), "B": np.zeros((3, 256), dtype=int)}
cert_group = {"A": np.zeros((3, 256), dtype=int), "B": np.zeros((3, 256), dtype=int)}
cert_gscale = {"A": np.zeros((3, 256), dtype=object), "B": np.zeros((3, 256), dtype=object)}

for layer in [1, 2, 3]:
    tl = time.time()
    n_vars_start = n_vars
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

    canon_to_gid = {}
    gid_to_varcol = {}
    gid_to_members = {}
    new_u_entries = []  # list of (u_num_at_bshift, bshift)

    next_expr = {"A": [], "B": []}
    counts = {"A": [0, 0, 0], "B": [0, 0, 0]}
    next_shift = layer_shift

    for net in ["A", "B"]:
        for i in range(256):
            vec = pre_vecs[net][i]
            lo_s, hi_s, b_shift = build_bounds(vec, layer_shift, n_vars_start, u_int, u_shift)
            if hi_s <= 0:
                kind = 0
                counts[net][0] += 1
                cert_kind[net][layer - 1, i] = 0
                next_expr[net].append([])
            elif lo_s >= 0:
                kind = 1
                counts[net][1] += 1
                cert_kind[net][layer - 1, i] = 1
                next_expr[net].append([(col, val) for col, val in enumerate(vec) if val != 0])
            else:
                kind = 2
                counts[net][2] += 1
                cert_kind[net][layer - 1, i] = 2
                canon, gscale = canonical_ray_int(vec)
                if canon not in canon_to_gid:
                    gid = len(canon_to_gid)
                    canon_to_gid[canon] = gid
                    varcol = n_vars
                    n_vars += 1
                    var_names.append(f"g[{layer},{gid}]")
                    gid_to_varcol[gid] = varcol
                    gid_to_members[gid] = []
                    # e[layer, gid] = canon / 2^layer_shift
                    # upper bound of vec / 2^layer_shift is hi_s / 2^b_shift, so for e = vec / gscale:
                    # Wait: hi_s is divisible by gscale because vec == gscale * canon!
                    assert hi_s % gscale == 0
                    new_u_entries.append((hi_s // gscale, b_shift))
                else:
                    gid = canon_to_gid[canon]
                    varcol = gid_to_varcol[gid]
                cert_group[net][layer - 1, i] = gid
                cert_gscale[net][layer - 1, i] = gscale
                gid_to_members[gid].append((net, i, gscale))
                # output is gscale * G_gid = (gscale * 2^layer_shift) * G_gid / 2^layer_shift
                next_expr[net].append([(varcol, gscale << layer_shift)])

    # Update u_int and u_shift for new g variables
    if new_u_entries:
        b_shift_new = new_u_entries[0][1]
        assert b_shift_new >= u_shift
        if b_shift_new > u_shift:
            diff = b_shift_new - u_shift
            u_int = [v << diff for v in u_int]
            u_shift = b_shift_new
        for u_num, bs in new_u_entries:
            assert bs == u_shift
            u_int.append(u_num)

    # Analyze group matching between A and B
    n_both = sum(1 for m in gid_to_members.values() if any(x[0] == "A" for x in m) and any(x[0] == "B" for x in m))
    n_only_A = sum(1 for m in gid_to_members.values() if all(x[0] == "A" for x in m))
    n_only_B = sum(1 for m in gid_to_members.values() if all(x[0] == "B" for x in m))
    multi_A = sum(1 for m in gid_to_members.values() if sum(1 for x in m if x[0] == "A") > 1)
    multi_B = sum(1 for m in gid_to_members.values() if sum(1 for x in m if x[0] == "B") > 1)
    print(f"Layer {layer} ({time.time()-tl:.2f}s): shift={layer_shift}, u_shift={u_shift}")
    print(f"  A kinds (0,1,2)={counts['A']}, B kinds (0,1,2)={counts['B']}")
    print(f"  Total kind-2 groups={len(canon_to_gid)}: shared={n_both}, only_A={n_only_A}, only_B={n_only_B}, multi_in_A={multi_A}, multi_in_B={multi_B}")

    prev_expr = next_expr
    prev_shift = next_shift

# Now compute output layer 4: y_A and y_B!
layer = 4
sW = max(W_shift["A_W4"], W_shift["B_W4"])
sb = max(W_shift["A_b4"], W_shift["B_b4"])
out_shift = max(prev_shift + sW, sb)

y_vecs = {}
for net in ["A", "B"]:
    Wm = W_int[f"{net}_W4"]
    Ws = W_shift[f"{net}_W4"]
    bv = W_int[f"{net}_b4"]
    bs = W_shift[f"{net}_b4"]
    mul_W = 1 << (out_shift - prev_shift - Ws)
    mul_b = 1 << (out_shift - bs)
    vec = [0] * n_vars
    vec[0] = bv[0] * mul_b
    p_ex = prev_expr[net]
    for j in range(256):
        w = Wm[0, j]
        if w and p_ex[j]:
            wm = w * mul_W
            for col, coeff in p_ex[j]:
                vec[col] += wm * coeff
    y_vecs[net] = vec

diff_vec = [y_vecs["A"][c] - y_vecs["B"][c] for c in range(n_vars)]
nnz_diff = [(c, var_names[c], diff_vec[c]) for c in range(n_vars) if diff_vec[c] != 0]
print(f"\nOutput layer 4: out_shift={out_shift}, total vars={n_vars}")
print(f"Number of nonzero coefficients in (y_A - y_B): {len(nnz_diff)}")
for c, name, val in nnz_diff[:30]:
    f = Fraction(val, 1 << out_shift)
    print(f"  {name}: {float(f):.8g} (exact {f})")

if len(nnz_diff) > 0:
    lo_d, hi_d, bd_shift = build_bounds(diff_vec, out_shift, n_vars, u_int, u_shift)
    print(f"Interval bounds on (y_A - y_B): [{float(Fraction(lo_d, 1 << bd_shift)):.6g}, {float(Fraction(hi_d, 1 << bd_shift)):.6g}]")
