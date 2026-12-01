# WHY: Run exact canonical layer-by-layer affine and interval analysis across L1, L2, L3, and output to test if a canonical certificate exists or see where A and B diverge.
import numpy as np
from fractions import Fraction
import math, time

t0 = time.time()

def exact_int_matmul(A_obj, B_obj):
    """Exact matrix multiplication of 2D object arrays of Python ints using base-2^24 int64 limbs."""
    m, k = A_obj.shape
    k2, n = B_obj.shape
    assert k == k2
    BASE = 1 << 24
    MASK = BASE - 1

    def to_limbs(M):
        # Handle arbitrary signed Python ints by separating sign or balanced digits
        # Simpler: split into non-negative M_pos and M_neg, or signed limbs
        # Use signed limbs: while nonzero, limb = val % BASE (in [0, BASE-1]), wait: for negative Python ints,
        # balanced base or sign-magnitude! Sign-magnitude: sign * sum(limb_p * BASE^p)
        # Even easier: M = M_pos - M_neg where both >= 0? Wait, signed limbs with remainder in (-BASE/2, BASE/2]:
        # Let's just track max abs to know number of limbs, and do balanced limbs!
        # Max |a_p * b_q * k| <= k * (BASE/2)^2. For k<=512, 512 * 2^46 = 2^55 << 2^63.
        max_v = 0
        for v in M.ravel():
            av = -v if v < 0 else v
            if av > max_v:
                max_v = av
        if max_v == 0:
            return []
        limbs = []
        cur = M.copy()
        HALF = BASE >> 1
        while True:
            rem = np.empty(cur.shape, dtype=np.int64)
            nxt = np.empty(cur.shape, dtype=object)
            any_nz = False
            for idx in np.ndindex(cur.shape):
                v = cur[idx]
                q, r = divmod(v + HALF, BASE)
                r -= HALF
                rem[idx] = r
                nxt[idx] = q
                if q != 0:
                    any_nz = True
            limbs.append(rem)
            if not any_nz:
                break
            cur = nxt
        return limbs

    Al = to_limbs(A_obj)
    Bl = to_limbs(B_obj)
    out = np.zeros((m, n), dtype=object)
    for i in range(m):
        for j in range(n):
            out[i, j] = 0
    for p, Ap in enumerate(Al):
        for q, Bq in enumerate(Bl):
            prod = Ap @ Bq  # exact int64 since k<=512 -> max <= 512 * 2^46 = 2^55 < 2^63
            shift = 24 * (p + q)
            for i in range(m):
                for j in range(n):
                    val = int(prod[i, j])
                    if val:
                        out[i, j] += val << shift
    return out

def arr_to_int_and_denom(arr):
    """Convert float64 array of dyadic rationals to (object array of Python ints, power-of-2 denom)."""
    max_k = 0
    for v in arr.ravel():
        if v != 0.0:
            d = Fraction(float(v)).denominator
            k = d.bit_length() - 1
            if k > max_k:
                max_k = k
    denom = 1 << max_k
    out = np.empty(arr.shape, dtype=object)
    for idx in np.ndindex(arr.shape):
        f = Fraction(float(arr[idx]))
        out[idx] = f.numerator * (denom // f.denominator)
    return out, denom

def exact_group_scales(members_ratios):
    """Given list of positive Fraction ratios r_i = z_i / z_canon, find exact float64 scales s_i in [1e-12, 1e12]
    such that s_i / s_0 == r_i / r_0 exactly."""
    r0 = members_ratios[0]
    rel = [r / r0 for r in members_ratios]
    # Find lcm of denominators of rel
    L = 1
    for r in rel:
        L = math.lcm(L, r.denominator)
    # Strip factors of 2 from L if possible so we stay nicely scaled, or just pick power-of-2 shift
    # Actually multiply all rel by L -> all exact positive integers!
    ints = [int(r * L) for r in rel]
    g = 0
    for v in ints:
        g = math.gcd(g, v)
    ints = [v // g for v in ints]
    # Check if all fit in exact float64 (<= 2^53 or odd part <= 2^53)
    scales_frac = []
    # Normalize by power of 2 so median/first is near 1
    s0_bits = ints[0].bit_length() - 1
    shift = s0_bits  # divide by 2^shift so s0 in [1, 2)
    for v in ints:
        # Check odd part <= 2^53
        odd = v
        while odd % 2 == 0:
            odd //= 2
        assert odd < (1 << 53), f"Scale odd part too large for exact float64: {odd}"
        f = Fraction(v, 1 << shift)
        fv = float(f)
        assert Fraction(fv) == f, f"Float64 not exact for {f}"
        assert 1e-12 <= fv <= 1e12, f"Scale out of range: {fv}"
        scales_frac.append(f)
    return scales_frac

# State of current variables:
# col 0: constant 1
# cols 1..16: x_0..x_15 in [-1, 1]
# cols 17..: g[l, k] in [0, u[l, k]] (stored as exact Fractions)
var_names = ["1"] + [f"x_{j}" for j in range(16)]
var_lo = [Fraction(1)] + [Fraction(-1)] * 16
var_hi = [Fraction(1)] + [Fraction(1)] * 16

# Represent each network's layer l-1 outputs as (N_out x n_vars) exact rational matrix:
# Specifically stored as (int_matrix, common_denom) where entry = int_matrix[i, j] / common_denom.
# Initially layer 0 output is x (16 x 17): row j has 1 at col j+1.
n_vars = 17
H_prev = {}
for net in ["A", "B"]:
    M = np.empty((16, n_vars), dtype=object)
    for i in range(16):
        for j in range(n_vars):
            M[i, j] = 1 if j == i + 1 else 0
    H_prev[net] = (M, 1)

cert = {
    "a_kind": np.zeros((3, 256), dtype=np.float64),
    "a_group": np.zeros((3, 256), dtype=np.float64),
    "a_scale": np.ones((3, 256), dtype=np.float64),
    "b_kind": np.zeros((3, 256), dtype=np.float64),
    "b_group": np.zeros((3, 256), dtype=np.float64),
    "b_scale": np.ones((3, 256), dtype=np.float64),
}

def row_bounds(row_ints, denom, var_lo_num, var_hi_num, bound_denom):
    # row_ints[j] / denom * var[j], var[j] in [var_lo_num[j]/bound_denom, var_hi_num[j]/bound_denom]
    lo_sum = 0
    hi_sum = 0
    for j, c in enumerate(row_ints):
        if c == 0:
            continue
        if c > 0:
            lo_sum += c * var_lo_num[j]
            hi_sum += c * var_hi_num[j]
        else:
            lo_sum += c * var_hi_num[j]
            hi_sum += c * var_lo_num[j]
    tot_denom = denom * bound_denom
    return Fraction(lo_sum, tot_denom), Fraction(hi_sum, tot_denom)

for layer in [1, 2, 3]:
    tl = time.time()
    # Compute exact pre-activation expressions Z[net] = W_l @ H_prev[net] + b_l
    Z_int = {}
    Z_den = {}
    for net in ["A", "B"]:
        W_int, W_den = arr_to_int_and_denom(W[f"{net}_W{layer}"])
        b_int, b_den = arr_to_int_and_denom(W[f"{net}_b{layer}"])
        H_int, H_den = H_prev[net]
        prod = exact_int_matmul(W_int, H_int) # denom = W_den * H_den
        p_den = W_den * H_den
        c_den = math.lcm(p_den, b_den)
        mul_p = c_den // p_den
        mul_b = c_den // b_den
        if mul_p != 1:
            for idx in np.ndindex(prod.shape):
                prod[idx] *= mul_p
        for i in range(256):
            prod[i, 0] += b_int[i] * mul_b
        # Reduce entire matrix by gcd of all entries and c_den
        g = c_den
        for v in prod.ravel():
            if v:
                g = math.gcd(g, abs(v))
                if g == 1:
                    break
        if g > 1:
            c_den //= g
            for idx in np.ndindex(prod.shape):
                prod[idx] //= g
        Z_int[net] = prod
        Z_den[net] = c_den

    # Common denominator for var_lo, var_hi
    b_den = 1
    for f in var_lo:
        b_den = math.lcm(b_den, f.denominator)
    for f in var_hi:
        b_den = math.lcm(b_den, f.denominator)
    var_lo_num = [f.numerator * (b_den // f.denominator) for f in var_lo]
    var_hi_num = [f.numerator * (b_den // f.denominator) for f in var_hi]

    # Compute bounds and classify
    kinds = {"A": [0]*256, "B": [0]*256}
    bounds = {"A": [None]*256, "B": [None]*256}
    groups_map = {} # canon_int_tuple -> list of (net, i, abs_scale_Fraction, row_ints, den)
    group_order = [] # preserve order of first appearance (A before B, index order)

    for net in ["A", "B"]:
        k0 = k1 = k2 = 0
        M = Z_int[net]
        den = Z_den[net]
        for i in range(256):
            row = M[i]
            lo, hi = row_bounds(row, den, var_lo_num, var_hi_num, b_den)
            bounds[net][i] = (lo, hi)
            if hi <= 0:
                kinds[net][i] = 0
                k0 += 1
            elif lo >= 0:
                kinds[net][i] = 1
                k1 += 1
            else:
                kinds[net][i] = 2
                k2 += 1
                # Canonicalize row by dividing by positive gcd of row entries!
                # Wait: positive gcd makes the primitive integer vector unique up to positive scalar multiple!
                g = 0
                for v in row:
                    if v:
                        g = math.gcd(g, abs(v))
                assert g > 0
                canon = tuple(v // g for v in row)
                # Actual expression is (g / den) * canon
                scale_rel = Fraction(g, den)
                if canon not in groups_map:
                    groups_map[canon] = []
                    group_order.append(canon)
                groups_map[canon].append((net, i, scale_rel, lo, hi))
        print(f"Layer {layer} {net}: kind0={k0}, kind1={k1}, kind2={k2} (Z_den bits={den.bit_length()})")

    n_groups = len(group_order)
    both = sum(1 for c in group_order if any(x[0]=='A' for x in groups_map[c]) and any(x[0]=='B' for x in groups_map[c]))
    only_a = sum(1 for c in group_order if all(x[0]=='A' for x in groups_map[c]))
    only_b = sum(1 for c in group_order if all(x[0]=='B' for x in groups_map[c]))
    print(f"Layer {layer} groups: total={n_groups}, in_both={both}, only_A={only_a}, only_B={only_b} (time={time.time()-tl:.2f}s)")

    # Assign group IDs, scales, and new variables g[layer, k]
    new_var_start = n_vars
    scales_assigned = {"A": [Fraction(1)]*256, "B": [Fraction(1)]*256}
    group_assigned = {"A": [0]*256, "B": [0]*256}

    for gid, canon in enumerate(group_order):
        members = groups_map[canon]
        ratios = [m[2] for m in members]
        scales_frac = exact_group_scales(ratios)
        # First member defines e[layer, gid] = z_0 / s_0
        # u[layer, gid] = max(0, hi_0 / s_0)
        hi0 = members[0][4]
        s0 = scales_frac[0]
        u = max(Fraction(0), hi0 / s0)
        var_names.append(f"g[{layer},{gid}]")
        var_lo.append(Fraction(0))
        var_hi.append(u)
        for (net, i, _, _, _), sf in zip(members, scales_frac):
            group_assigned[net][i] = gid
            scales_assigned[net][i] = sf

    n_vars_new = len(var_names)

    # Record into cert
    for net, pfx in [("A", "a"), ("B", "b")]:
        for i in range(256):
            cert[f"{pfx}_kind"][layer - 1, i] = float(kinds[net][i])
            cert[f"{pfx}_group"][layer - 1, i] = float(group_assigned[net][i])
            cert[f"{pfx}_scale"][layer - 1, i] = float(scales_assigned[net][i])

    # Build H_next[net] (256 x n_vars_new)
    for net in ["A", "B"]:
        # Find common denominator of Z_den[net] (for kind 1) and scales_assigned[net] (for kind 2)
        h_den = Z_den[net]
        for i in range(256):
            if kinds[net][i] == 2:
                h_den = math.lcm(h_den, scales_assigned[net][i].denominator)
        H_mat = np.empty((256, n_vars_new), dtype=object)
        for i in range(256):
            for j in range(n_vars_new):
                H_mat[i, j] = 0
        mul_z = h_den // Z_den[net]
        M = Z_int[net]
        for i in range(256):
            kd = kinds[net][i]
            if kd == 0:
                pass
            elif kd == 1:
                for j in range(n_vars):
                    H_mat[i, j] = M[i, j] * mul_z
            else:
                gid = group_assigned[net][i]
                sf = scales_assigned[net][i]
                H_mat[i, new_var_start + gid] = sf.numerator * (h_den // sf.denominator)
        H_prev[net] = (H_mat, h_den)

    n_vars = n_vars_new

# Output layer (layer 4)
Y_expr = {}
for net in ["A", "B"]:
    W_int, W_den = arr_to_int_and_denom(W[f"{net}_W4"])
    b_int, b_den = arr_to_int_and_denom(W[f"{net}_b4"])
    H_int, H_den = H_prev[net]
    prod = exact_int_matmul(W_int, H_int) # shape (1, n_vars)
    p_den = W_den * H_den
    c_den = math.lcm(p_den, b_den)
    mul_p = c_den // p_den
    mul_b = c_den // b_den
    row = [Fraction(prod[0, j] * mul_p + (b_int[0] * mul_b if j == 0 else 0), c_den) for j in range(n_vars)]
    Y_expr[net] = row

diffs = [(j, var_names[j], Y_expr["A"][j], Y_expr["B"][j], Y_expr["A"][j] - Y_expr["B"][j])
         for j in range(n_vars) if Y_expr["A"][j] != Y_expr["B"][j]]
print(f"\nOutput comparison: total vars={n_vars}, differing coefficients={len(diffs)} (total time={time.time()-t0:.2f}s)")
for item in diffs[:30]:
    print(f"  var {item[0]:4d} ({item[1]:10s}): A={float(item[2]):14.6g}, B={float(item[3]):14.6g}, diff={float(item[4]):14.6g}")
if len(diffs) > 30:
    print(f"  ... and {len(diffs)-30} more")

# Compute interval bound on y_A - y_B from the affine expression!
diff_lo = Fraction(0)
diff_hi = Fraction(0)
for j in range(n_vars):
    d = Y_expr["A"][j] - Y_expr["B"][j]
    if d > 0:
        diff_lo += d * var_lo[j]
        diff_hi += d * var_hi[j]
    elif d < 0:
        diff_lo += d * var_hi[j]
        diff_hi += d * var_lo[j]
print(f"Interval bound on y_A - y_B: [{float(diff_lo):.6g}, {float(diff_hi):.6g}]")
