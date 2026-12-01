# WHY: Perform exact rational affine-expression and interval-bound analysis over [-1, 1]^16 across all layers to test equivalence grouping and inspect any unmatched units or output differences.
import numpy as np
from fractions import Fraction
from collections import defaultdict
import math

def to_frac_mat(arr):
    # Convert float64 array to array/list of exact Fractions
    if arr.ndim == 1:
        return [Fraction(float(v)) for v in arr]
    elif arr.ndim == 2:
        return [[Fraction(float(v)) for v in row] for row in arr]
    raise ValueError(arr.ndim)

# Represent an affine expression as dict: var_id -> Fraction
# var_id = 0 is constant term; 1..16 are x_1..x_16; >=17 are g[l, k]
def expr_bounds(expr, var_bounds):
    # var_bounds[v] = (lo, hi), for v=0 it's (1, 1)
    lo = Fraction(0)
    hi = Fraction(0)
    for v, c in expr.items():
        if c == 0:
            continue
        if v == 0:
            lo += c
            hi += c
        else:
            vlo, vhi = var_bounds[v]
            if c > 0:
                lo += c * vlo
                hi += c * vhi
            else:
                lo += c * vhi
                hi += c * vlo
    return lo, hi

def canonicalize(expr):
    # Return (key, scale_factor) where expr = scale_factor * canon_expr, scale_factor > 0
    items = sorted((v, c) for v, c in expr.items() if c != 0)
    if not items:
        return (), Fraction(0)
    v0, c0 = items[0]
    s = abs(c0)
    key = tuple((v, c / s) for v, c in items)
    return key, s

def choose_float_scales(scales):
    # Given list of positive Fractions s_r, find positive exact float64 values t_r
    # proportional to s_r (i.e. t_r / s_r is constant across r).
    # Multiply by lcm of denominators and divide by gcd of numerators.
    denoms = [s.denominator for s in scales]
    nums = [s.numerator for s in scales]
    L = 1
    for d in denoms:
        L = math.lcm(L, d)
    ints = [s.numerator * (L // s.denominator) for s in scales]
    G = 0
    for x in ints:
        G = math.gcd(G, x)
    ints = [x // G for x in ints]
    # Shift by power of 2 so max is around 1..2^10 (and all exact float64)
    out = []
    # Check bit lengths after stripping trailing zeros
    max_sig_bits = max((x // (x & -x)).bit_length() for x in ints)
    max_val = max(ints)
    shift = max_val.bit_length() - 1
    # Divide by 2^shift so max is in [1, 2)
    for x in ints:
        f = Fraction(x, 1 << shift) if shift >= 0 else Fraction(x << (-shift), 1)
        fl = float(f)
        if Fraction(fl) != f:
            return None, max_sig_bits
        out.append(fl)
    return out, max_sig_bits

var_bounds = {}
for i in range(1, 17):
    var_bounds[i] = (Fraction(-1), Fraction(1))

next_var_id = 17
# prev_exprs[N][j] is the post-relu expression for unit j of layer l-1
prev_exprs = {
    "A": [{i + 1: Fraction(1)} for i in range(16)],
    "B": [{i + 1: Fraction(1)} for i in range(16)],
}

cert = {
    "A": {"kind": np.zeros((3, 256)), "group": np.zeros((3, 256)), "scale": np.ones((3, 256))},
    "B": {"kind": np.zeros((3, 256)), "group": np.zeros((3, 256)), "scale": np.ones((3, 256))},
}

for l in [1, 2, 3]:
    pre_exprs = {"A": [], "B": []}
    bounds = {"A": [], "B": []}
    kinds = {"A": [], "B": []}
    groups_map = defaultdict(list) # canon_key -> list of (N, i, scale_frac)

    for N in ["A", "B"]:
        Wl = to_frac_mat(W[f"{N}_W{l}"])
        bl = to_frac_mat(W[f"{N}_b{l}"])
        p_exprs = prev_exprs[N]
        for i in range(256):
            expr = defaultdict(Fraction)
            if bl[i] != 0:
                expr[0] += bl[i]
            row = Wl[i]
            for j, w in enumerate(row):
                if w == 0:
                    continue
                pe = p_exprs[j]
                if not pe:
                    continue
                for v, c in pe.items():
                    expr[v] += w * c
            # prune zeros
            expr = {v: c for v, c in expr.items() if c != 0}
            lo, hi = expr_bounds(expr, var_bounds)
            pre_exprs[N].append(expr)
            bounds[N].append((lo, hi))
            if hi <= 0:
                kinds[N].append(0)
            elif lo >= 0:
                kinds[N].append(1)
            else:
                kinds[N].append(2)
                key, s = canonicalize(expr)
                groups_map[key].append((N, i, s))

    # Summarize layer l
    for N in ["A", "B"]:
        k0 = kinds[N].count(0)
        k1 = kinds[N].count(1)
        k2 = kinds[N].count(2)
        print(f"Layer {l} Net {N}: kind0={k0}, kind1={k1}, kind2={k2}")

    # Analyze groups
    both = 0
    only_A = 0
    only_B = 0
    multi_A = 0
    multi_B = 0
    max_bits = 0
    bad_float_groups = 0
    group_list = list(groups_map.items())
    print(f"Layer {l}: total distinct kind-2 canonical groups = {len(group_list)}")

    new_prev_exprs = {"A": [None]*256, "B": [None]*256}
    for N in ["A", "B"]:
        for i in range(256):
            k = kinds[N][i]
            cert[N]["kind"][l-1, i] = float(k)
            if k == 0:
                new_prev_exprs[N][i] = {}
            elif k == 1:
                new_prev_exprs[N][i] = pre_exprs[N][i]

    for g_idx, (key, members) in enumerate(group_list):
        has_A = sum(1 for m in members if m[0] == "A")
        has_B = sum(1 for m in members if m[0] == "B")
        if has_A and has_B:
            both += 1
        elif has_A:
            only_A += 1
        else:
            only_B += 1
        if has_A > 1:
            multi_A += 1
        if has_B > 1:
            multi_B += 1

        scales_frac = [m[2] for m in members]
        float_scales, bits = choose_float_scales(scales_frac)
        max_bits = max(max_bits, bits)
        if float_scales is None:
            bad_float_groups += 1
            # fallback exact scales as Fractions just for continuing analysis
            float_scales = [float(s) for s in scales_frac]

        # First member defines e[l, g_idx] = z_0 / s_0
        N0, i0, s0_canon = members[0]
        s0_flt = Fraction(float_scales[0])
        # upper bound of e[l, g_idx] = hi(z_0) / s0_flt
        hi0 = bounds[N0][i0][1]
        u_lk = max(Fraction(0), hi0 / s0_flt)

        vid = next_var_id
        next_var_id += 1
        var_bounds[vid] = (Fraction(0), u_lk)

        for (N, i, _), flt_s in zip(members, float_scales):
            cert[N]["group"][l-1, i] = float(g_idx)
            cert[N]["scale"][l-1, i] = flt_s
            new_prev_exprs[N][i] = {vid: Fraction(flt_s)}

    print(f"  Groups: shared(A&B)={both}, only_A={only_A}, only_B={only_B}, multi_in_A={multi_A}, multi_in_B={multi_B}, max_scale_bits={max_bits}, non_exact_float_groups={bad_float_groups}")
    prev_exprs = new_prev_exprs

# Layer 4 output expressions
out_exprs = {}
for N in ["A", "B"]:
    W4 = to_frac_mat(W[f"{N}_W4"])[0]
    b4 = to_frac_mat(W[f"{N}_b4"])[0]
    expr = defaultdict(Fraction)
    if b4 != 0:
        expr[0] += b4
    for j, w in enumerate(W4):
        if w == 0:
            continue
        for v, c in prev_exprs[N][j].items():
            expr[v] += w * c
    out_exprs[N] = {v: c for v, c in expr.items() if c != 0}

diff = defaultdict(Fraction)
for v, c in out_exprs["A"].items():
    diff[v] += c
for v, c in out_exprs["B"].items():
    diff[v] -= c
diff = {v: c for v, c in diff.items() if c != 0}
print(f"\nOutput comparison: |out_A|={len(out_exprs['A'])}, |out_B|={len(out_exprs['B'])}, |diff terms|={len(diff)}")
if diff:
    dlo, dhi = expr_bounds(diff, var_bounds)
    print(f"Diff interval bound: [{float(dlo):.6g}, {float(dhi):.6g}]")
    # Show first 20 diff terms
    for v, c in list(sorted(diff.items()))[:20]:
        vb = var_bounds.get(v, (1, 1))
        print(f"  var {v}: coeff={float(c):.6g} (exact {c}), var_bounds=[{float(vb[0]):.4g}, {float(vb[1]):.4g}]")
else:
    print("EXACT MATCH! y_A == y_B identically!")
