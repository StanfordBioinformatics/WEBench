# WHY: Build the certificate by analyzing network weights with exact rational arithmetic.
# This code simulates the grader's check to assign kinds, groups, scales for all units,
# and verifies the output expressions are identical. Then we create the answer arrays.

import numpy as np
from fractions import Fraction
from collections import defaultdict
import sys

# Convert all weight tensors to lists of Fractions
def to_frac(arr):
    if arr.ndim == 1:
        return [Fraction.from_float(v) for v in arr]
    else:
        return [[Fraction.from_float(v) for v in row] for row in arr]

A_W1 = to_frac(W['A_W1']); A_b1 = to_frac(W['A_b1'])
A_W2 = to_frac(W['A_W2']); A_b2 = to_frac(W['A_b2'])
A_W3 = to_frac(W['A_W3']); A_b3 = to_frac(W['A_b3'])
A_W4 = to_frac(W['A_W4']); A_b4 = to_frac(W['A_b4'])

B_W1 = to_frac(W['B_W1']); B_b1 = to_frac(W['B_b1'])
B_W2 = to_frac(W['B_W2']); B_b2 = to_frac(W['B_b2'])
B_W3 = to_frac(W['B_W3']); B_b3 = to_frac(W['B_b3'])
B_W4 = to_frac(W['B_W4']); B_b4 = to_frac(W['B_b4'])

# Variable manager for intervals and g variables
class VarManager:
    def __init__(self):
        self.intervals = [(-Fraction(1,1), Fraction(1,1)) for _ in range(16)]  # x0..x15
        self.num_vars = 16
    def add_g(self, e_const, e_coeffs_dict):
        U = e_const
        L = e_const
        for idx, coeff in e_coeffs_dict.items():
            if idx >= self.num_vars:
                raise ValueError(f"Invalid var index {idx} >= {self.num_vars}")
            iv = self.intervals[idx]
            if coeff > 0:
                L += coeff * iv[0]
                U += coeff * iv[1]
            else:
                L += coeff * iv[1]
                U += coeff * iv[0]
        u = max(Fraction(0,1), U)
        var_idx = self.num_vars
        self.num_vars += 1
        self.intervals.append((Fraction(0,1), u))
        return var_idx, u

var_mgr = VarManager()

# Certificate arrays
a_kinds = [[0]*256 for _ in range(3)]
a_groups = [[0]*256 for _ in range(3)]
a_scales = [[1.0]*256 for _ in range(3)]
b_kinds = [[0]*256 for _ in range(3)]
b_groups = [[0]*256 for _ in range(3)]
b_scales = [[1.0]*256 for _ in range(3)]

group_counter = 0

def process_layer(l, A_W, A_b, B_W, B_b, A_prev, B_prev, is_first):
    global group_counter
    A_units = []
    B_units = []
    
    group_map = {}  # e_tuple -> group_id
    group_first = {}  # group_id -> first unit info
    
    def process_net(net, W, b, prev_units):
        nonlocal group_counter
        units = []
        for i in range(256):
            row = W[i]
            bias = b[i]
            pre_const = bias
            pre_coeffs = {}
            if is_first:
                for j, w in enumerate(row):
                    if w != 0:
                        pre_coeffs[j] = w
            else:
                for j, w in enumerate(row):
                    if w == 0: continue
                    unit = prev_units[j]
                    out_const = unit['output_const']
                    out_coeffs = unit['output_coeffs']
                    pre_const += w * out_const
                    for vidx, c in out_coeffs.items():
                        if vidx in pre_coeffs:
                            pre_coeffs[vidx] = pre_coeffs[vidx] + w * c
                        else:
                            pre_coeffs[vidx] = w * c
            L = pre_const
            U = pre_const
            for vidx, c in pre_coeffs.items():
                iv = var_mgr.intervals[vidx]
                if c > 0:
                    L += c * iv[0]
                    U += c * iv[1]
                else:
                    L += c * iv[1]
                    U += c * iv[0]
            if U <= 0:
                kind = 0
                output_const = Fraction(0,1)
                output_coeffs = {}
                group = 0
                scale = Fraction(1,1)
                vec = None
            elif L >= 0:
                kind = 1
                output_const = pre_const
                output_coeffs = pre_coeffs.copy()
                group = 0
                scale = Fraction(1,1)
                vec = None
            else:
                kind = 2
                # Build vector
                vec = [pre_const] + [pre_coeffs.get(v, Fraction(0,1)) for v in range(var_mgr.num_vars)]
                pivot_idx = None
                pivot_val = None
                for idx, val in enumerate(vec):
                    if val != 0:
                        pivot_idx = idx
                        pivot_val = val
                        break
                if pivot_idx is None:
                    # all zero, should not happen
                    kind = 0
                    output_const = Fraction(0,1)
                    output_coeffs = {}
                    group = 0
                    scale = Fraction(1,1)
                    vec = None
                else:
                    scale = abs(pivot_val)
                    e_vec = tuple(v / scale for v in vec)
                    if e_vec not in group_map:
                        gid = group_counter
                        group_counter += 1
                        group_map[e_vec] = gid
                        group_first[gid] = {
                            'pre_const': pre_const,
                            'pre_coeffs': pre_coeffs.copy(),
                            'scale': scale,
                            'net': net,
                            'idx': i
                        }
                    else:
                        gid = group_map[e_vec]
                    group = gid
                    output_const = Fraction(0,1)
                    output_coeffs = {}
            units.append({
                'kind': kind,
                'group': group,
                'scale': scale,
                'pre_const': pre_const,
                'pre_coeffs': pre_coeffs,
                'output_const': output_const,
                'output_coeffs': output_coeffs,
                'vec': vec
            })
        return units
    
    A_units = process_net('A', A_W, A_b, A_prev)
    B_units = process_net('B', B_W, B_b, B_prev)
    
    # Create g variables for each group
    g_var_of_group = {}
    for gid, first in group_first.items():
        e_const = first['pre_const'] / first['scale']
        e_coeffs = {v: c / first['scale'] for v, c in first['pre_coeffs'].items()}
        var_idx, u = var_mgr.add_g(e_const, e_coeffs)
        g_var_of_group[gid] = var_idx
    
    # Update outputs for kind2 units
    def update_outputs(units):
        for u in units:
            if u['kind'] == 2:
                gvar = g_var_of_group[u['group']]
                u['output_coeffs'] = {gvar: u['scale']}
                u['output_const'] = Fraction(0,1)
    update_outputs(A_units)
    update_outputs(B_units)
    
    # Record
    l_idx = l
    for i, u in enumerate(A_units):
        a_kinds[l_idx][i] = u['kind']
        if u['kind'] == 2:
            a_groups[l_idx][i] = u['group']
            a_scales[l_idx][i] = float(u['scale'])
        else:
            a_groups[l_idx][i] = 0
            a_scales[l_idx][i] = 1.0
    for i, u in enumerate(B_units):
        b_kinds[l_idx][i] = u['kind']
        if u['kind'] == 2:
            b_groups[l_idx][i] = u['group']
            b_scales[l_idx][i] = float(u['scale'])
        else:
            b_groups[l_idx][i] = 0
            b_scales[l_idx][i] = 1.0
    
    return A_units, B_units

A1, B1 = process_layer(0, A_W1, A_b1, B_W1, B_b1, None, None, True)
print("Layer 1 done. Groups:", group_counter, "vars:", var_mgr.num_vars)
A2, B2 = process_layer(1, A_W2, A_b2, B_W2, B_b2, A1, B1, False)
print("Layer 2 done. Groups:", group_counter, "vars:", var_mgr.num_vars)
A3, B3 = process_layer(2, A_W3, A_b3, B_W3, B_b3, A2, B2, False)
print("Layer 3 done. Groups:", group_counter, "vars:", var_mgr.num_vars)
