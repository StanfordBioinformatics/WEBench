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

# Global variable management
class VarManager:
    def __init__(self):
        # variables: 0..15 are x_0..x_15
        self.intervals = [(-Fraction(1,1), Fraction(1,1)) for _ in range(16)]  # (L, U)
        self.num_vars = 16
        self.g_info = []  # list of dict with 'layer', 'group', 'e_expr' (list of Fractions length num_vars+1: const then coeffs), 'scale'? not needed
    
    def add_g(self, e_const, e_coeffs_dict):
        # e_coeffs_dict: var_idx -> coeff (Fraction)
        # e = e_const + sum e_coeffs_dict[var] * var
        # compute upper bound of e
        U = e_const
        L = e_const
        for idx, coeff in e_coeffs_dict.items():
            if idx >= self.num_vars:
                raise ValueError("Invalid var index")
            iv = self.intervals[idx]
            if coeff > 0:
                L += coeff * iv[0]
                U += coeff * iv[1]
            else:
                L += coeff * iv[1]
                U += coeff * iv[0]
        u = max(Fraction(0,1), U)
        # Add new variable
        var_idx = self.num_vars
        self.num_vars += 1
        self.intervals.append((Fraction(0,1), u))
        # Store e expression for potential debugging? Not needed later.
        return var_idx, u

var_mgr = VarManager()

# We will process layer by layer.
# For each layer, we have a list of units for A and B separately.
# Each unit is a dict: 
#  'net': 'A' or 'B'
#  'layer': l (0-indexed, 0 for first hidden)
#  'index': i
#  'kind': int (0,1,2)
#  'group': int (if kind2)
#  'scale': Fraction (if kind2)
#  'pre_const': Fraction, 'pre_coeffs': dict var_idx -> Fraction (the pre-activation expression in terms of variables at time of processing this layer)
#  'output_const': Fraction, 'output_coeffs': dict var_idx -> Fraction (the output expression, used for next layer)

# For layer 1, we first process A then B.
# After processing, we create g variables for groups, then update output_coeffs for kind2 units.

# We'll store the final kind, group, scale arrays for answer.

a_kinds = [[0]*256 for _ in range(3)]
a_groups = [[0]*256 for _ in range(3)]
a_scales = [[1.0]*256 for _ in range(3)]  # default scale 1.0 for non-kind2
b_kinds = [[0]*256 for _ in range(3)]
b_groups = [[0]*256 for _ in range(3)]
b_scales = [[1.0]*256 for _ in range(3)]

# global group counter
group_counter = 0

# For each layer, we need to keep the units' output expressions for next layer.
# We'll store them in lists A_prev_units, B_prev_units.
# For layer 1, the "previous" is the input, but we handle it specially.

def process_layer(l, A_W, A_b, B_W, B_b, A_prev, B_prev, is_first):
    global group_counter
    # A_prev, B_prev: lists of dicts with 'output_const', 'output_coeffs' for the previous layer.
    # For is_first, these are not used; we directly use x.
    # Returns (A_units, B_units) for this layer, each list of dicts with keys:
    # 'kind', 'group', 'scale', 'pre_const', 'pre_coeffs', 'output_const', 'output_coeffs'
    A_units = []
    B_units = []
    
    # For grouping kind2 units: map e_tuple -> group_id and first unit info.
    # e_tuple is tuple of Fractions: (const, coeff_x0..15, coeff_g's...)
    # We'll build e_tuple from pre_const and pre_coeffs normalized by scale.
    group_map = {}  # e_tuple -> group_id
    group_first = {}  # group_id -> dict with 'pre_const', 'pre_coeffs', 'scale' of first unit
    
    # Process a single network's layer
    def process_net(net, W, b, prev_units):
        units = []
        for i in range(256):
            row = W[i]
            bias = b[i]
            # Compute pre-activation expression
            pre_const = bias
            pre_coeffs = {}  # var_idx -> coeff
            if is_first:
                # layer 1: sum_j row[j] * x_j
                for j, w in enumerate(row):
                    if w != 0:
                        pre_coeffs[j] = w
            else:
                # sum over prev_units: row[j] * (output of unit j)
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
            # Compute bounds
            L = pre_const
            U = pre_const
            for vidx, c in pre_coeffs.items():
                if vidx >= var_mgr.num_vars:
                    raise ValueError("var index out of range")
                iv = var_mgr.intervals[vidx]
                if c > 0:
                    L += c * iv[0]
                    U += c * iv[1]
                else:
                    L += c * iv[1]
                    U += c * iv[0]
            # Determine kind
            if U <= 0:
                kind = 0
                output_const = Fraction(0,1)
                output_coeffs = {}
                group = 0
                scale = Fraction(1,1)
            elif L >= 0:
                kind = 1
                output_const = pre_const
                output_coeffs = pre_coeffs.copy()
                group = 0
                scale = Fraction(1,1)
            else:
                kind = 2
                # Normalize to find group
                # Build vector: const, then coeffs for vars 0..num_vars-1 in order
                vec = [pre_const] + [pre_coeffs.get(v, Fraction(0,1)) for v in range(var_mgr.num_vars)]
                # Find first non-zero
                pivot_idx = None
                pivot_val = None
                for idx, val in enumerate(vec):
                    if val != 0:
                        pivot_idx = idx
                        pivot_val = val
                        break
                if pivot_idx is None:
                    # all zero - should not happen because L<0<U implies non-zero? Actually if all zero, pre=0, bounds 0, would be kind0/1. So safe.
                    kind = 0
                    output_const = Fraction(0,1)
                    output_coeffs = {}
                    group = 0
                    scale = Fraction(1,1)
                else:
                    scale = abs(pivot_val)
                    # e = z / scale
                    e_vec = tuple(v / scale for v in vec)
                    # Find or create group
                    if e_vec not in group_map:
                        gid = group_counter
                        group_counter += 1
                        group_map[e_vec] = gid
                        group_first[gid] = {
                            'pre_const': pre_const,
                            'pre_coeffs': pre_coeffs.copy(),
                            'scale': scale
                        }
                    else:
                        gid = group_map[e_vec]
                    group = gid
                    # output will be set after g variables created
                    # For now, placeholder
                    output_const = Fraction(0,1)
                    output_coeffs = {}  # will fill after g creation
                    # But we need to store pre_const, pre_coeffs, scale for later output assignment
            units.append({
                'kind': kind,
                'group': group,
                'scale': scale,
                'pre_const': pre_const,
                'pre_coeffs': pre_coeffs,
                'output_const': output_const,
                'output_coeffs': output_coeffs,
                'vec': vec if kind==2 else None,
                'pivot_val': pivot_val if kind==2 else None
            })
        return units
    
    A_units = process_net('A', A_W, A_b, A_prev)
    B_units = process_net('B', B_W, B_b, B_prev)
    
    # Now create g variables for each new group of this layer
    # We need to compute e for each group (from first unit) and add g variable.
    # Then update output_coeffs for all kind2 units.
    # But note: the groups formed in this layer may include units from both A and B.
    # The first unit of each group (in order A then B) defines e.
    # Our group_map currently maps e_vec to gid. But we need to know which unit is first.
    # Since we processed A then B, and within each in index order, the first unit with that e_vec is the first one.
    # We can record the first unit info when we first encounter the e_vec.
    # In the code above, group_first[gid] is set when the first unit with that e_vec is processed.
    # That's correct.
    
    # For each group, compute its g variable
    g_var_of_group = {}  # gid -> var_idx
    for gid, first in group_first.items():
        # e = first['pre_const'] / first['scale'] + sum (first['pre_coeffs'][v] / first['scale']) * var
        e_const = first['pre_const'] / first['scale']
        e_coeffs = {v: c / first['scale'] for v, c in first['pre_coeffs'].items()}
        var_idx, u = var_mgr.add_g(e_const, e_coeffs)
        g_var_of_group[gid] = var_idx
        # Also store for possible debugging
        first['g_var'] = var_idx
    
    # Now update output_coeffs for kind2 units
    def update_outputs(units):
        for u in units:
            if u['kind'] == 2:
                gvar = g_var_of_group[u['group']]
                u['output_coeffs'] = {gvar: u['scale']}
                u['output_const'] = Fraction(0,1)
            elif u['kind'] == 1:
                # output is pre-activation itself
                pass  # already set
            else:
                # kind 0
                pass  # already zero
    update_outputs(A_units)
    update_outputs(B_units)
    
    # Record certificate arrays for this layer
    l_idx = l  # 0,1,2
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

# Process layer 1
A_prev = None
B_prev = None
A1, B1 = process_layer(0, A_W1, A_b1, B_W1, B_b1, A_prev, B_prev, True)
print("Layer 1 done. Groups:", group_counter, "vars:", var_mgr.num_vars)

# Process layer 2
A2, B2 = process_layer(1, A_W2, A_b2, B_W2, B_b2, A1, B1, False)
print("Layer 2 done. Groups:", group_counter, "vars:", var_mgr.num_vars)

# Process layer 3
A3, B3 = process_layer(2, A_W3, A_b3, B_W3, B_b3, A2, B2, False)
print("Layer 3 done. Groups:", group_counter, "vars:", var_mgr.num_vars)
