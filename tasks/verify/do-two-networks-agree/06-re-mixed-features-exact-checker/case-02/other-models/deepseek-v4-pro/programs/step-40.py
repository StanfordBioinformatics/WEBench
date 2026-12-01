# WHY: Debug layer 3 groups and their total coefficients in the final output.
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
            if coeff > 0:
                L += coeff * iv[0]; U += coeff * iv[1]
            else:
                L += coeff * iv[1]; U += coeff * iv[0]
        u = max(Fraction(0,1), U)
        var_idx = self.num_vars
        self.num_vars += 1
        self.intervals.append((Fraction(0,1), u))
        return var_idx, u

var_mgr = VarManager()

# We'll rebuild the process but keep track of group units and their scales per network.
# We'll store for each layer a list of groups with their gvar and the units in each network.

layers_groups = []  # list of dict: group_id -> {'gvar': int, 'A_units': [(idx, scale)], 'B_units': [(idx, scale)]}

def process_layer(l, A_W, A_b, B_W, B_b, A_prev, B_prev, is_first):
    group_map = {}
    group_first = {}
    group_units = defaultdict(list)  # gid -> list of (net, idx, scale)
    next_gid = [0]
    
    def process_net(net, W, b, prev_units):
        units = []
        for i in range(256):
            row = W[i]; bias = b[i]
            pre_const = bias
            pre_coeffs = {}
            if is_first:
                for j, w in enumerate(row):
                    if w != 0: pre_coeffs[j] = w
            else:
                for j, w in enumerate(row):
                    if w == 0: continue
                    u_prev = prev_units[j]
                    pre_const += w * u_prev['output_const']
                    for vidx, c in u_prev['output_coeffs'].items():
                        if vidx in pre_coeffs:
                            pre_coeffs[vidx] = pre_coeffs[vidx] + w * c
                        else:
                            pre_coeffs[vidx] = w * c
            L = pre_const; U = pre_const
            for vidx, c in pre_coeffs.items():
                iv = var_mgr.intervals[vidx]
                if c > 0:
                    L += c * iv[0]; U += c * iv[1]
                else:
                    L += c * iv[1]; U += c * iv[0]
            if U <= 0:
                kind = 0; output_const = Fraction(0,1); output_coeffs = {}
                group = 0; scale = Fraction(1,1)
            elif L >= 0:
                kind = 1; output_const = pre_const; output_coeffs = pre_coeffs.copy()
                group = 0; scale = Fraction(1,1)
            else:
                kind = 2
                vec = [pre_const] + [pre_coeffs.get(v, Fraction(0,1)) for v in range(var_mgr.num_vars)]
                pivot_idx = None; pivot_val = None
                for idx, val in enumerate(vec):
                    if val != 0:
                        pivot_idx = idx; pivot_val = val; break
                if pivot_idx is None:
                    kind = 0; output_const = Fraction(0,1); output_coeffs = {}
                    group = 0; scale = Fraction(1,1)
                else:
                    scale = abs(pivot_val)
                    e_tuple = tuple(v / scale for v in vec)
                    if e_tuple not in group_map:
                        gid = next_gid[0]
                        next_gid[0] += 1
                        group_map[e_tuple] = gid
                        group_first[gid] = {'pre_const': pre_const, 'pre_coeffs': pre_coeffs.copy(), 'scale': scale}
                    else:
                        gid = group_map[e_tuple]
                    group = gid
                    group_units[gid].append((net, i, scale))
                    output_const = Fraction(0,1); output_coeffs = {}
            units.append({
                'kind': kind, 'group': group, 'scale': scale,
                'output_const': output_const, 'output_coeffs': output_coeffs
            })
        return units
    
    A_units = process_net('A', A_W, A_b, A_prev)
    B_units = process_net('B', B_W, B_b, B_prev)
    
    g_var_of_group = {}
    for gid, first in group_first.items():
        e_const = first['pre_const'] / first['scale']
        e_coeffs = {v: c / first['scale'] for v, c in first['pre_coeffs'].items()}
        var_idx, u = var_mgr.add_g(e_const, e_coeffs)
        g_var_of_group[gid] = var_idx
    
    def update_outputs(units):
        for u in units:
            if u['kind'] == 2:
                gvar = g_var_of_group[u['group']]
                u['output_const'] = Fraction(0,1)
                u['output_coeffs'] = {gvar: u['scale']}
    update_outputs(A_units)
    update_outputs(B_units)
    
    # Store group info
    layer_groups = {}
    for gid in group_first:
        layer_groups[gid] = {
            'gvar': g_var_of_group[gid],
            'A_units': [(idx, scale) for net, idx, scale in group_units.get(gid, []) if net == 'A'],
            'B_units': [(idx, scale) for net, idx, scale in group_units.get(gid, []) if net == 'B']
        }
    layers_groups.append(layer_groups)
    
    return A_units, B_units

A1, B1 = process_layer(0, A_W1, A_b1, B_W1, B_b1, None, None, True)
A2, B2 = process_layer(1, A_W2, A_b2, B_W2, B_b2, A1, B1, False)
A3, B3 = process_layer(2, A_W3, A_b3, B_W3, B_b3, A2, B2, False)

# Compute final output coefficients per group
def get_group_coeffs(W4, units, layer_groups):
    # returns dict: gvar -> total coefficient in this network
    coeffs = defaultdict(lambda: Fraction(0,1))
    for j, w in enumerate(W4[0]):
        if w == 0: continue
        u = units[j]
        if u['kind'] == 2:
            gvar = list(u['output_coeffs'].keys())[0]
            scale = u['output_coeffs'][gvar]
            coeffs[gvar] += w * scale
        elif u['kind'] == 1:
            # kind1 units contribute to constant and x/g variables directly
            # but for group analysis, we can ignore here.
            pass
    return coeffs

coeffs_A = get_group_coeffs(A_W4, A3, layers_groups[2])
coeffs_B = get_group_coeffs(B_W4, B3, layers_groups[2])

# Check A-only groups
print("Layer 3 groups:")
only_A_coeff = 0
only_B_coeff = 0
shared_mismatch = 0
for gid, info in layers_groups[2].items():
    gvar = info['gvar']
    A_units = info['A_units']
    B_units = info['B_units']
    cA = coeffs_A.get(gvar, Fraction(0,1))
    cB = coeffs_B.get(gvar, Fraction(0,1))
    if not B_units:
        # A-only
        if cA != 0:
            print(f" A-only group {gid}: A units {A_units}, coeff A={float(cA):.6f}, B=0")
            only_A_coeff += abs(float(cA))
    elif not A_units:
        if cB != 0:
            print(f" B-only group {gid}: B units {B_units}, coeff B={float(cB):.6f}, A=0")
            only_B_coeff += abs(float(cB))
    else:
        if cA != cB:
            print(f" Shared group {gid}: A units {A_units}, B units {B_units}, coeff A={float(cA):.6f}, B={float(cB):.6f}")
            shared_mismatch += abs(float(cA - cB))
print(f"Total A-only non-zero coeff: {only_A_coeff:.6f}")
print(f"Total B-only non-zero coeff: {only_B_coeff:.6f}")
print(f"Total shared mismatch: {shared_mismatch:.6f}")
