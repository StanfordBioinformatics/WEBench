# WHY: Debug the certificate builder to see exact kind counts and group details for each layer.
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
        L = e_const
        U = e_const
        for idx, coeff in e_coeffs.items():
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

def process_layer(l, A_W, A_b, B_W, B_b, A_prev_out, B_prev_out, is_first):
    num_vars_start = var_mgr.num_vars
    
    pre_info = []
    for net, W, b, prev_out in [('A', A_W, A_b, A_prev_out), ('B', B_W, B_b, B_prev_out)]:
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
                    prev_const, prev_coeffs = prev_out[j]
                    pre_const += w * prev_const
                    for vidx, c in prev_coeffs.items():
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
                scale = Fraction(1,1)
            elif L >= 0:
                kind = 1
                scale = Fraction(1,1)
            else:
                kind = 2
                vec = [pre_const] + [pre_coeffs.get(v, Fraction(0,1)) for v in range(num_vars_start)]
                pivot_idx = None
                pivot_val = None
                for idx, val in enumerate(vec):
                    if val != 0:
                        pivot_idx = idx
                        pivot_val = val
                        break
                if pivot_idx is None:
                    kind = 0
                    scale = Fraction(1,1)
                else:
                    scale = abs(pivot_val)
            pre_info.append({
                'net': net, 'index': i,
                'pre_const': pre_const, 'pre_coeffs': pre_coeffs,
                'L': L, 'U': U, 'kind': kind, 'scale': scale
            })
    
    # Group kind 2 units
    group_map = {}
    group_gvar = {}
    next_gid = 0
    
    for info in pre_info:
        if info['kind'] != 2:
            continue
        pre_const = info['pre_const']
        pre_coeffs = info['pre_coeffs']
        scale = info['scale']
        vec = [pre_const] + [pre_coeffs.get(v, Fraction(0,1)) for v in range(num_vars_start)]
        e_tuple = tuple(v / scale for v in vec)
        if e_tuple not in group_map:
            gid = next_gid
            next_gid += 1
            group_map[e_tuple] = gid
            e_const = pre_const / scale
            e_coeffs = {}
            for v, c in pre_coeffs.items():
                coeff = c / scale
                if coeff != 0:
                    e_coeffs[v] = coeff
            gvar, u = var_mgr.add_g(e_const, e_coeffs)
            group_gvar[gid] = gvar
        else:
            gid = group_map[e_tuple]
        info['group'] = gid
    
    def build_output(net):
        out_list = []
        for info in pre_info:
            if info['net'] != net:
                continue
            if info['kind'] == 0:
                out_list.append((Fraction(0,1), {}))
            elif info['kind'] == 1:
                out_list.append((info['pre_const'], info['pre_coeffs'].copy()))
            else:
                gvar = group_gvar[info['group']]
                out_list.append((Fraction(0,1), {gvar: info['scale']}))
        return out_list
    
    A_out = build_output('A')
    B_out = build_output('B')
    
    # Statistics
    kinds_A = [0,0,0]
    kinds_B = [0,0,0]
    for info in pre_info:
        if info['net'] == 'A':
            kinds_A[info['kind']] += 1
        else:
            kinds_B[info['kind']] += 1
    print(f"Layer {l+1}:")
    print(f"  A kinds: 0={kinds_A[0]}, 1={kinds_A[1]}, 2={kinds_A[2]}")
    print(f"  B kinds: 0={kinds_B[0]}, 1={kinds_B[1]}, 2={kinds_B[2]}")
    A_groups = set()
    B_groups = set()
    for info in pre_info:
        if info['kind'] == 2:
            if info['net'] == 'A':
                A_groups.add(info['group'])
            else:
                B_groups.add(info['group'])
    only_A = A_groups - B_groups
    only_B = B_groups - A_groups
    shared = A_groups & B_groups
    print(f"  Groups: total {len(group_map)}, shared {len(shared)}, only A {len(only_A)}, only B {len(only_B)}")
    if only_A:
        # print first few
        for gid in list(only_A)[:3]:
            units = [info['index'] for info in pre_info if info['net']=='A' and info['kind']==2 and info['group']==gid]
            print(f"    gid {gid}: A units {units}")
    if only_B:
        for gid in list(only_B)[:3]:
            units = [info['index'] for info in pre_info if info['net']=='B' and info['kind']==2 and info['group']==gid]
            print(f"    gid {gid}: B units {units}")
    
    return A_out, B_out

A1_out, B1_out = process_layer(0, A_W1, A_b1, B_W1, B_b1, None, None, True)
A2_out, B2_out = process_layer(1, A_W2, A_b2, B_W2, B_b2, A1_out, B1_out, False)
A3_out, B3_out = process_layer(2, A_W3, A_b3, B_W3, B_b3, A2_out, B2_out, False)
