# WHY: debug layer 1 grouping and check specific units
import numpy as np
from fractions import Fraction
from collections import defaultdict

A_W1 = W['A_W1']; A_b1 = W['A_b1']
B_W1 = W['B_W1']; B_b1 = W['B_b1']

def to_fracs(arr):
    if arr.ndim == 1:
        return [Fraction.from_float(float(v)) for v in arr]
    else:
        return [[Fraction.from_float(float(v)) for v in row] for row in arr]

A_W1_f = to_fracs(A_W1)
A_b1_f = to_fracs(A_b1)
B_W1_f = to_fracs(B_W1)
B_b1_f = to_fracs(B_b1)

var_intervals = [(Fraction(-1,1), Fraction(1,1)) for _ in range(16)]

def get_pre_bounds(row, bias):
    L = bias
    U = bias
    for j, w in enumerate(row):
        if w > 0:
            L += w * var_intervals[j][0]
            U += w * var_intervals[j][1]
        else:
            L += w * var_intervals[j][1]
            U += w * var_intervals[j][0]
    return L, U

# Build groups
group_map = {}
group_first = {}
group_units = defaultdict(list)  # group_id -> list of (net, idx)
next_gid = 0

for net, W1, b1 in [('A', A_W1_f, A_b1_f), ('B', B_W1_f, B_b1_f)]:
    for i in range(256):
        row = W1[i]; bias = b1[i]
        L, U = get_pre_bounds(row, bias)
        if U <= 0:
            kind = 0
        elif L >= 0:
            kind = 1
        else:
            kind = 2
        if kind == 2:
            vec = [bias] + row
            # find pivot
            pivot_idx = None
            pivot_val = None
            for idx, val in enumerate(vec):
                if val != 0:
                    pivot_idx = idx
                    pivot_val = val
                    break
            if pivot_idx is None:
                kind = 0  # shouldn't happen
            else:
                scale = abs(pivot_val)
                e_vec = tuple(v / scale for v in vec)
                if e_vec not in group_map:
                    gid = next_gid
                    next_gid += 1
                    group_map[e_vec] = gid
                    group_first[gid] = (net, i, vec, scale)
                else:
                    gid = group_map[e_vec]
                group_units[gid].append((net, i))
        # store kind for later
        if net == 'A':
            a_kind_l1 = kind
        else:
            b_kind_l1 = kind

# Check groups with only A or only B
only_A = 0
only_B = 0
both = 0
for gid, units in group_units.items():
    has_A = any(net=='A' for net, _ in units)
    has_B = any(net=='B' for net, _ in units)
    if has_A and has_B:
        both += 1
    elif has_A:
        only_A += 1
        print("Only A group:", gid, "units:", units)
        # print the first unit's vec
        first_net, first_idx, first_vec, first_scale = group_first[gid]
        print("  first unit:", first_net, first_idx, "scale=", float(first_scale))
    elif has_B:
        only_B += 1
        print("Only B group:", gid, "units:", units)
print("Groups: both:", both, "only A:", only_A, "only B:", only_B)

# Now check the unmatched A indices from earlier (4,9,29,...) and see their kind and group
unmatched_A = [4,9,29,30,44,47,53,62,63,65,76,79,88,90,97,104,105,109,114,119,122,123,124,126,128,133,134,136,137,143,148,150,152,157,166,169,171,176,177,179,182,184,185,193,195,205,208,213,217,219,226,227,229,240,242,243,255]
print("\nChecking unmatched A units:")
for idx in unmatched_A[:10]:
    row = A_W1_f[idx]; bias = A_b1_f[idx]
    L, U = get_pre_bounds(row, bias)
    print(f"  A{idx}: L={float(L):.4f}, U={float(U):.4f}")
    if U <= 0: kind=0
    elif L >= 0: kind=1
    else: kind=2
    print(f"       kind={kind}")
    if kind == 2:
        vec = [bias] + row
        pivot_idx = None
        pivot_val = None
        for j, val in enumerate(vec):
            if val != 0:
                pivot_idx=j; pivot_val=val; break
        scale = abs(pivot_val)
        e_vec = tuple(v / scale for v in vec)
        gid = group_map.get(e_vec)
        print(f"       gid={gid}, scale={float(scale)}")
        if gid is not None:
            units_in_group = group_units[gid]
            print(f"       units in group: {units_in_group}")
