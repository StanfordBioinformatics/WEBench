# WHY: Continue analysis of layer 1 and compute scales.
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
print(f"Total kind 2: {len(kind2)}")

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
            u['c'] = c  # store the multiplier relative to representative
            placed = True
            break
    if not placed:
        groups.append([u])
        group_repr.append(v)
        u['c'] = Fraction(1, 1)

print(f"Number of groups: {len(groups)}")
sizes = [len(g) for g in groups]
print("Group sizes:", sorted(sizes, reverse=True))

# For each group, choose a base scale s0 such that for all units in group, s0 * c in [1e-12, 1e12].
# Also, we might want to keep the scale not too large/small to avoid huge numbers in later layers.
# Since the grader uses exact rationals, huge numbers could cause performance issues, but we can try to keep them moderate.
# We can set s0 to something like 1, but if some c is extremely small, s0*c might be < 1e-12. So we adjust.
# Let's find the range of c in each group and pick s0 to bring the median to 1, or just ensure all in range.
# But first, we need to know the c values. Let's compute min and max c for each group.
group_info = []
for g_idx, g_units in enumerate(groups):
    cs = [u['c'] for u in g_units]
    min_c = min(cs)
    max_c = max(cs)
    # We want to pick s0 such that s0 * min_c >= 1e-12 and s0 * max_c <= 1e12.
    # Also s0 > 0.
    # We can set s0 = 1.0, but as Fraction(1,1). Then check if scales are in range.
    # If not, we can scale the group by adjusting s0.
    # Let's just compute s0 = 1 for now and see if any scale is out of bounds.
    # The allowed range is [1e-12, 1e12]. 1e-12 is small, 1e12 is large. c is the ratio of two float64 rationals. Float64 range is ~1e-308 to 1e308, but ratios could be extreme if one weight is tiny and another huge. However, typical weights here are not extreme? Let's check.
    s0 = Fraction(1, 1)
    scales = [s0 * c for c in cs]
    min_scale = min(scales)
    max_scale = max(scales)
    group_info.append({'idx': g_idx, 'size': len(g_units), 'min_c': min_c, 'max_c': max_c, 'min_scale': min_scale, 'max_scale': max_scale})

# Print some stats
print("Group scale ranges (with s0=1):")
for info in group_info[:10]:
    print(f"Group {info['idx']}: size {info['size']}, min_scale {float(info['min_scale'])}, max_scale {float(info['max_scale'])}")
# Check if any scale is < 1e-12 or > 1e12
bad_groups = []
for info in group_info:
    if float(info['min_scale']) < 1e-12 or float(info['max_scale']) > 1e12:
        bad_groups.append(info)
print(f"Groups with scales out of bounds with s0=1: {len(bad_groups)}")
if bad_groups:
    for info in bad_groups[:5]:
        print(f"  Group {info['idx']}: min_scale {float(info['min_scale'])}, max_scale {float(info['max_scale'])}")
