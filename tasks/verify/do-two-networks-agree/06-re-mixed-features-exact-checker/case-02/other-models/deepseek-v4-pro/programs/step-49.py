# WHY: Attempt a universal kind-2 assignment: make every non-zero unit kind 2, group by exact e tuple.
# This should yield a valid certificate if the networks are equivalent.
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

class VarManager:
    def __init__(self):
        self.intervals = [(Fraction(-1,1), Fraction(1,1)) for _ in range(16)]
        self.num_vars = 16
    def add_g(self, e_const, e_coeffs):
        L = e_const; U = e_const
        for idx, coeff in e_coeffs.items():
            iv = self.intervals[idx]
            if coeff > 0: L += coeff * iv[0]; U += coeff * iv[1]
            else: L += coeff * iv[1]; U += coeff * iv[0]
        u = max(Fraction(0,1), U)
        var_idx = self.num_vars
        self.num_vars += 1
        self.intervals.append((Fraction(0,1), u))
        return var_idx, u

var_mgr = VarManager()

def process_layer_all_kind2(l, A_W, A_b, B_W, B_b, A_prev, B_prev, is_first):
    # Build list of (net, idx, pre_const, pre_coeffs) for all units
    all_units = []
    for net, W, b, prev in [('A', A_W, A_b, A_prev), ('B', B_W, B_b, B_prev)]:
        for i in range(256):
            row = W[i]; bias = b[i]
            pre_const = bias
            pre_coeffs = {}
            if is_first:
                for j, w in enumerate(row):
                    if w != 0:
                        pre_coeffs[j] = w
            else:
                for j, w in enumerate(row):
                    if w == 0: continue
                    u_prev = prev[j]
                    pre_const += w * u_prev['output_const']
                    for vidx, c in u_prev['output_coeffs'].items():
                        if vidx in pre_coeffs:
                            pre_coeffs[vidx] = pre_coeffs[vidx] + w * c
                        else:
                            pre_coeffs[vidx] = w * c
            all_units.append((net, i, pre_const, pre_coeffs))
    
    # Now group by e tuple, processing in order: A first, then B (as per all_units order)
    group_map = {}  # e_tuple -> group_id
    group_first = {}  # group_id -> first unit info
    unit_assignments = {'A': [None]*256, 'B': [None]*256}  # each: dict with kind, group, scale, output_const, output_coeffs
    next_gid = 0
    
    for net, i, pre_const, pre_coeffs in all_units:
        # Check if all zero
        all_zero = (pre_const == 0 and all(c == 0 for c in pre_coeffs.values()))
        if all_zero:
            unit_assignments[net][i] = {
                'kind': 0, 'group': 0, 'scale': Fraction(1,1),
                'output_const': Fraction(0,1), 'output_coeffs': {}
            }
            continue
        # Build vector
        vec = [pre_const] + [pre_coeffs.get(v, Fraction(0,1)) for v in range(var_mgr.num_vars)]
        pivot_idx = None; pivot_val = None
        for idx, val in enumerate(vec):
            if val != 0:
                pivot_idx = idx; pivot_val = val; break
        if pivot_idx is None:
            # all zero, already handled
            unit_assignments[net][i] = {
                'kind': 0, 'group': 0, 'scale': Fraction(1,1),
                'output_const': Fraction(0,1), 'output_coeffs': {}
            }
            continue
        scale = abs(pivot_val)
        e_tuple = tuple(v / scale for v in vec)
        if e_tuple not in group_map:
            gid = next_gid
            next_gid += 1
            group_map[e_tuple] = gid
            group_first[gid] = {'pre_const': pre_const, 'pre_coeffs': pre_coeffs.copy(), 'scale': scale}
        else:
            gid = group_map[e_tuple]
        unit_assignments[net][i] = {
            'kind': 2, 'group': gid, 'scale': scale,
            'output_const': Fraction(0,1), 'output_coeffs': {}  # placeholder
        }
    
    # Create g variables
    g_var_of_group = {}
    for gid, first in group_first.items():
        e_const = first['pre_const'] / first['scale']
        e_coeffs = {v: c / first['scale'] for v, c in first['pre_coeffs'].items()}
        var_idx, u = var_mgr.add_g(e_const, e_coeffs)
        g_var_of_group[gid] = var_idx
    
    # Update outputs for kind2 units
    for net in ['A', 'B']:
        for i in range(256):
            u = unit_assignments[net][i]
            if u['kind'] == 2:
                gvar = g_var_of_group[u['group']]
                u['output_const'] = Fraction(0,1)
                u['output_coeffs'] = {gvar: u['scale']}
    
    return unit_assignments['A'], unit_assignments['B']

A1, B1 = process_layer_all_kind2(0, A_W1, A_b1, B_W1, B_b1, None, None, True)
print("Layer 1 done. Groups:", len(set(u['group'] for u in A1 if u['kind']==2)), "vars:", var_mgr.num_vars)
A2, B2 = process_layer_all_kind2(1, A_W2, A_b2, B_W2, B_b2, A1, B1, False)
print("Layer 2 done. Groups:", len(set(u['group'] for u in A2 if u['kind']==2)), "vars:", var_mgr.num_vars)
A3, B3 = process_layer_all_kind2(2, A_W3, A_b3, B_W3, B_b3, A2, B2, False)
print("Layer 3 done. Groups:", len(set(u['group'] for u in A3 if u['kind']==2)), "vars:", var_mgr.num_vars)

def compute_output(W4, b4, units):
    out_const = b4[0]
    out_coeffs = {}
    for j, w in enumerate(W4[0]):
        if w == 0: continue
        u = units[j]
        out_const += w * u['output_const']
        for vidx, c in u['output_coeffs'].items():
            if vidx in out_coeffs:
                out_coeffs[vidx] = out_coeffs[vidx] + w * c
            else:
                out_coeffs[vidx] = w * c
    return out_const, out_coeffs

yA_const, yA_coeffs = compute_output(A_W4, A_b4, A3)
yB_const, yB_coeffs = compute_output(B_W4, B_b4, B3)

print("yA constant:", yA_const, "coeffs count:", len(yA_coeffs))
print("yB constant:", yB_const, "coeffs count:", len(yB_coeffs))
if yA_const == yB_const and yA_coeffs == yB_coeffs:
    print("Outputs identical!")
else:
    print("Outputs differ.")
    keys = set(yA_coeffs.keys()) | set(yB_coeffs.keys())
    diff_keys = [k for k in keys if yA_coeffs.get(k, Fraction(0,1)) != yB_coeffs.get(k, Fraction(0,1))]
    print(f"Number of differing variables: {len(diff_keys)}")
    for k in diff_keys[:10]:
        va = yA_coeffs.get(k, Fraction(0,1))
        vb = yB_coeffs.get(k, Fraction(0,1))
        print(f"  var {k}: A={va}, B={vb}")
