# WHY: Debug the certificate builder to find which groups in layer 2/3 have only A or only B.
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

def process_layer(layer_idx, A_W, A_b, B_W, B_b, A_prev_units, B_prev_units, is_first):
    group_map = {}
    group_first = {}
    group_units = defaultdict(list)  # gid -> list of (net, idx)
    next_group_id = [0]
    
    def process_net(net_name, W, b, prev_units):
        units = []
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
                    u_prev = prev_units[j]
                    pre_const += w * u_prev['output_const']
                    for vidx, c in u_prev['output_coeffs'].items():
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
                output_const = Fraction(0,1); output_coeffs = {}
                group = 0; scale = Fraction(1,1)
            elif L >= 0:
                kind = 1
                output_const = pre_const; output_coeffs = pre_coeffs.copy()
                group = 0; scale = Fraction(1,1)
            else:
                kind = 2
                vec = [pre_const] + [pre_coeffs.get(v, Fraction(0,1)) for v in range(var_mgr.num_vars)]
                pivot_idx = None; pivot_val = None
                for idx, val in enumerate(vec):
                    if val != 0:
                        pivot_idx = idx; pivot_val = val; break
                if pivot_idx is None:
                    kind = 0
                    output_const = Fraction(0,1); output_coeffs = {}
                    group = 0; scale = Fraction(1,1)
                else:
                    scale = abs(pivot_val)
                    e_tuple = tuple(v / scale for v in vec)
                    if e_tuple not in group_map:
                        gid = next_group_id[0]
                        next_group_id[0] += 1
                        group_map[e_tuple] = gid
                        group_first[gid] = {'pre_const': pre_const, 'pre_coeffs': pre_coeffs.copy(), 'scale': scale}
                    else:
                        gid = group_map[e_tuple]
                    group = gid
                    group_units[gid].append((net_name, i))
                    output_const = Fraction(0,1); output_coeffs = {}
            units.append({
                'kind': kind, 'group': group, 'scale': scale,
                'pre_const': pre_const, 'pre_coeffs': pre_coeffs,
                'output_const': output_const, 'output_coeffs': output_coeffs
            })
        return units
    
    A_units = process_net('A', A_W, A_b, A_prev_units)
    B_units = process_net('B', B_W, B_b, B_prev_units)
    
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
    
    # Debug: check groups with only A or only B
    only_A_groups = []
    only_B_groups = []
    for gid, lst in group_units.items():
        has_A = any(n=='A' for n,_ in lst)
        has_B = any(n=='B' for n,_ in lst)
        if not has_B:
            only_A_groups.append(gid)
        if not has_A:
            only_B_groups.append(gid)
    if only_A_groups or only_B_groups:
        print(f"Layer {layer_idx+1}: only A groups: {len(only_A_groups)}, only B groups: {len(only_B_groups)}")
        for gid in only_A_groups[:5]:
            print(f"  gid {gid}: units {group_units[gid]}")
        for gid in only_B_groups[:5]:
            print(f"  gid {gid}: units {group_units[gid]}")
    else:
        print(f"Layer {layer_idx+1}: all groups have both A and B.")
    
    return A_units, B_units

A1, B1 = process_layer(0, A_W1, A_b1, B_W1, B_b1, None, None, True)
A2, B2 = process_layer(1, A_W2, A_b2, B_W2, B_b2, A1, B1, False)
A3, B3 = process_layer(2, A_W3, A_b3, B_W3, B_b3, A2, B2, False)

# Check output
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
if yA_const == yB_const and yA_coeffs == yB_coeffs:
    print("Outputs identical!")
else:
    print("Outputs differ.")
    # count differences
    keys = set(yA_coeffs.keys()) | set(yB_coeffs.keys())
    diff_keys = [k for k in keys if yA_coeffs.get(k, Fraction(0,1)) != yB_coeffs.get(k, Fraction(0,1))]
    print(f"Number of differing variables: {len(diff_keys)}")
