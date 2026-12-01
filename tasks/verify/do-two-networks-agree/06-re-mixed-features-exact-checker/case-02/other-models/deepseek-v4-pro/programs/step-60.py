# WHY: Rebuild all-kind2 certificate and analyze group balance.
import numpy as np
from fractions import Fraction
from collections import defaultdict

def to_frac(arr):
    if arr.ndim == 1:
        return [Fraction.from_float(float(v)) for v in arr]
    else:
        return [[Fraction.from_float(float(v)) for v in row] for row in arr]

A_W1 = to_frac(W['A_W1']); A_b1 = to_frac(W['A_b1'])
A_W2 = to_frac(W['A_W2']); A_b2 = to_frac(W['A_b2'])
A_W3 = to_frac(W['A_W3']); A_b3 = to_frac(W['A_b3'])
A_W4 = to_frac(W['A_W4']); A_b4 = to_frac(W['A_b4'])

B_W1 = to_frac(W['B_W1']); B_b1 = to_frac(W['B_b1'])
B_W2 = to_frac(W['B_W2']); B_b2 = to_frac(W['B_b2'])
B_W3 = to_frac(W['B_W3']); B_b3 = to_frac(W['B_b3'])
B_W4 = to_frac(W['B_W4']); B_b4 = to_frac(W['B_b4'])

var_intervals = [(Fraction(-1,1), Fraction(1,1)) for _ in range(16)]
num_vars = 16

# We'll process layers, but for all-kind2 we assign kind 2 to every unit with non-zero pre-activation.
# We need to process layer by layer, building expressions using only previous layer's g vars.
# We'll store for each layer: list of (const, coeffs_dict) for each unit's pre-activation.
# After processing a layer, we group by e, create g vars, and define outputs = {gvar: scale}.

def process_layer_all_kind2(l, A_W, A_b, B_W, B_b, A_prev_out, B_prev_out, is_first):
    global num_vars
    layer_groups = {}  # e_tuple -> gid
    group_info = []    # list of (gvar, e_const, e_coeffs, u)
    
    A_pre = []  # list of (const, coeffs, scale, gid) for each unit
    B_pre = []
    
    def compute_pre(net, W, b, prev_out):
        pre_list = []
        for i in range(256):
            row = W[i]; bias = b[i]
            const = bias
            coeffs = {}
            if is_first:
                for j, w in enumerate(row):
                    if w != 0:
                        coeffs[j] = w
            else:
                for j, w in enumerate(row):
                    if w == 0: continue
                    prev_const, prev_coeffs = prev_out[j]
                    const += w * prev_const
                    for vidx, c in prev_coeffs.items():
                        if vidx in coeffs:
                            coeffs[vidx] = coeffs[vidx] + w * c
                        else:
                            coeffs[vidx] = w * c
            # Check if all zero
            all_zero = (const == 0 and all(c == 0 for c in coeffs.values()))
            if all_zero:
                pre_list.append((Fraction(0,1), {}, Fraction(1,1), -1))  # gid -1 for zero
            else:
                # Build vector using current num_vars (which includes only previous layer's g vars)
                vec = [const] + [coeffs.get(v, Fraction(0,1)) for v in range(num_vars)]
                pivot_idx = None; pivot_val = None
                for idx, val in enumerate(vec):
                    if val != 0:
                        pivot_idx = idx; pivot_val = val; break
                if pivot_idx is None:
                    pre_list.append((Fraction(0,1), {}, Fraction(1,1), -1))
                else:
                    scale = abs(pivot_val)
                    e_tuple = tuple(v / scale for v in vec)
                    if e_tuple not in layer_groups:
                        gid = len(layer_groups)
                        layer_groups[e_tuple] = gid
                        # compute upper bound of e
                        e_const = const / scale
                        e_coeffs = {}
                        U = e_const
                        for v, c in coeffs.items():
                            coeff = c / scale
                            if coeff != 0:
                                e_coeffs[v] = coeff
                                iv = var_intervals[v]
                                if coeff > 0:
                                    U += coeff * iv[1]
                                else:
                                    U += coeff * iv[0]
                        u = max(Fraction(0,1), U)
                        group_info.append((gid, e_const, e_coeffs, u))
                    else:
                        gid = layer_groups[e_tuple]
                    pre_list.append((const, coeffs, scale, gid))
        return pre_list
    
    A_pre = compute_pre('A', A_W, A_b, A_prev_out)
    B_pre = compute_pre('B', B_W, B_b, B_prev_out)
    
    # Now create g variables for the groups (but only for groups that have at least one unit)
    gvar_of_group = {}
    for gid, e_const, e_coeffs, u in group_info:
        gvar = num_vars
        num_vars += 1
        var_intervals.append((Fraction(0,1), u))
        gvar_of_group[gid] = gvar
    
    # Build output expressions for each unit
    A_out = []
    for const, coeffs, scale, gid in A_pre:
        if gid == -1:
            A_out.append((Fraction(0,1), {}))
        else:
            gvar = gvar_of_group[gid]
            A_out.append((Fraction(0,1), {gvar: scale}))
    B_out = []
    for const, coeffs, scale, gid in B_pre:
        if gid == -1:
            B_out.append((Fraction(0,1), {}))
        else:
            gvar = gvar_of_group[gid]
            B_out.append((Fraction(0,1), {gvar: scale}))
    
    # For debugging: record group compositions
    group_A_units = defaultdict(list)
    group_B_units = defaultdict(list)
    for i, (_, _, scale, gid) in enumerate(A_pre):
        if gid != -1:
            group_A_units[gid].append((i, scale))
    for i, (_, _, scale, gid) in enumerate(B_pre):
        if gid != -1:
            group_B_units[gid].append((i, scale))
    
    print(f"Layer {l+1}: groups={len(group_info)}, A units={len(A_out)}, B units={len(B_out)}")
    # Check A-only/B-only groups
    only_A = []
    only_B = []
    for gid in range(len(group_info)):
        has_A = gid in group_A_units
        has_B = gid in group_B_units
        if has_A and not has_B:
            only_A.append(gid)
        if has_B and not has_A:
            only_B.append(gid)
    if only_A or only_B:
        print(f"  Only A groups: {len(only_A)}, Only B groups: {len(only_B)}")
        # For each, compute total coefficient in its network (will be computed later)
    return A_out, B_out, group_info, group_A_units, group_B_units, gvar_of_group

A1_out, B1_out, gi1, gA1, gB1, gv1 = process_layer_all_kind2(0, A_W1, A_b1, B_W1, B_b1, None, None, True)
A2_out, B2_out, gi2, gA2, gB2, gv2 = process_layer_all_kind2(1, A_W2, A_b2, B_W2, B_b2, A1_out, B1_out, False)
A3_out, B3_out, gi3, gA3, gB3, gv3 = process_layer_all_kind2(2, A_W3, A_b3, B_W3, B_b3, A2_out, B2_out, False)

# Compute final output coefficients
def compute_coeffs(W4, out_list):
    coeffs = defaultdict(lambda: Fraction(0,1))
    for i, w in enumerate(W4[0]):
        if w == 0: continue
        const, cdict = out_list[i]
        for gvar, coeff in cdict.items():
            coeffs[gvar] += w * coeff
    return coeffs

coeffs_A = compute_coeffs(A_W4, A3_out)
coeffs_B = compute_coeffs(B_W4, B3_out)

# Compare
all_gvars = set(coeffs_A.keys()) | set(coeffs_B.keys())
diff_gvars = []
for gv in sorted(all_gvars):
    ca = coeffs_A.get(gv, Fraction(0,1))
    cb = coeffs_B.get(gv, Fraction(0,1))
    if ca != cb:
        diff_gvars.append((gv, ca, cb))
print(f"Total differing gvars: {len(diff_gvars)}")
for gv, ca, cb in diff_gvars[:10]:
    print(f"  gvar {gv}: A={float(ca)}, B={float(cb)}")
