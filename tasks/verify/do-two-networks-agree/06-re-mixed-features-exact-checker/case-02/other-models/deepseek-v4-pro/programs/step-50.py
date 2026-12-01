# WHY: Search for a B layer 3 unit whose pre-activation is proportional to A3[1]'s pre-activation.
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

# Build up to layer 2 with the same kind assignment as before (using bounds)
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

def process_layer(l, A_W, A_b, B_W, B_b, A_prev, B_prev, is_first):
    group_map = {}; group_first = {}; next_gid = [0]
    def process_net(net, W, b, prev_units):
        units = []
        for i in range(256):
            row = W[i]; bias = b[i]
            pre_const = bias; pre_coeffs = {}
            if is_first:
                for j, w in enumerate(row):
                    if w != 0: pre_coeffs[j] = w
            else:
                for j, w in enumerate(row):
                    if w == 0: continue
                    u_prev = prev_units[j]
                    pre_const += w * u_prev['output_const']
                    for vidx, c in u_prev['output_coeffs'].items():
                        if vidx in pre_coeffs: pre_coeffs[vidx] += w * c
                        else: pre_coeffs[vidx] = w * c
            L = pre_const; U = pre_const
            for vidx, c in pre_coeffs.items():
                iv = var_mgr.intervals[vidx]
                if c > 0: L += c * iv[0]; U += c * iv[1]
                else: L += c * iv[1]; U += c * iv[0]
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
                    if val != 0: pivot_idx = idx; pivot_val = val; break
                if pivot_idx is None:
                    kind = 0; output_const = Fraction(0,1); output_coeffs = {}
                    group = 0; scale = Fraction(1,1)
                else:
                    scale = abs(pivot_val)
                    e_tuple = tuple(v / scale for v in vec)
                    if e_tuple not in group_map:
                        gid = next_gid[0]; next_gid[0] += 1
                        group_map[e_tuple] = gid
                        group_first[gid] = {'pre_const': pre_const, 'pre_coeffs': pre_coeffs.copy(), 'scale': scale}
                    else:
                        gid = group_map[e_tuple]
                    group = gid
                    output_const = Fraction(0,1); output_coeffs = {}
            units.append({
                'kind': kind, 'group': group, 'scale': scale,
                'pre_const': pre_const, 'pre_coeffs': pre_coeffs,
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
    def update(units):
        for u in units:
            if u['kind'] == 2:
                gvar = g_var_of_group[u['group']]
                u['output_const'] = Fraction(0,1)
                u['output_coeffs'] = {gvar: u['scale']}
    update(A_units); update(B_units)
    return A_units, B_units, group_map, group_first

A1, B1, gm1, gf1 = process_layer(0, A_W1, A_b1, B_W1, B_b1, None, None, True)
A2, B2, gm2, gf2 = process_layer(1, A_W2, A_b2, B_W2, B_b2, A1, B1, False)

# Now for layer 3, let's manually compute pre-activation for A[1] and search for matching B unit.
i = 1
row = A_W3[i]; bias = A_b3[i]
pre_const = bias
pre_coeffs = {}
for j, w in enumerate(row):
    if w == 0: continue
    u_prev = A2[j]
    pre_const += w * u_prev['output_const']
    for vidx, c in u_prev['output_coeffs'].items():
        if vidx in pre_coeffs: pre_coeffs[vidx] += w * c
        else: pre_coeffs[vidx] = w * c
print("A3[1] pre_const:", pre_const)
print("pre_coeffs count:", len(pre_coeffs))
vecA = [pre_const] + [pre_coeffs.get(v, Fraction(0,1)) for v in range(var_mgr.num_vars)]
# find pivot
pivot_idx_A = None; pivot_val_A = None
for idx, val in enumerate(vecA):
    if val != 0: pivot_idx_A = idx; pivot_val_A = val; break
scaleA = abs(pivot_val_A)
eA = tuple(v / scaleA for v in vecA)

# Search B
found = False
for j in range(256):
    rowB = B_W3[j]; biasB = B_b3[j]
    pre_constB = biasB
    pre_coeffsB = {}
    for k, w in enumerate(rowB):
        if w == 0: continue
        u_prev = B2[k]
        pre_constB += w * u_prev['output_const']
        for vidx, c in u_prev['output_coeffs'].items():
            if vidx in pre_coeffsB: pre_coeffsB[vidx] += w * c
            else: pre_coeffsB[vidx] = w * c
    vecB = [pre_constB] + [pre_coeffsB.get(v, Fraction(0,1)) for v in range(var_mgr.num_vars)]
    pivot_idx_B = None; pivot_val_B = None
    for idx, val in enumerate(vecB):
        if val != 0: pivot_idx_B = idx; pivot_val_B = val; break
    if pivot_idx_B is None: continue
    scaleB = abs(pivot_val_B)
    eB = tuple(v / scaleB for v in vecB)
    if eA == eB:
        print(f"Match found: B unit {j}")
        found = True
        break
if not found:
    print("No match for A3[1]")
    # Check if any B unit's e is a scalar multiple of eA? But eA is normalized with first non-zero = ±1. So if proportional, eB should be exactly equal.
    # Let's check if there is a B unit with proportional z. That is, exists ratio r > 0 such that vecB = r * vecA.
    for j in range(256):
        rowB = B_W3[j]; biasB = B_b3[j]
        pre_constB = biasB
        pre_coeffsB = {}
        for k, w in enumerate(rowB):
            if w == 0: continue
            u_prev = B2[k]
            pre_constB += w * u_prev['output_const']
            for vidx, c in u_prev['output_coeffs'].items():
                if vidx in pre_coeffsB: pre_coeffsB[vidx] += w * c
                else: pre_coeffsB[vidx] = w * c
        vecB = [pre_constB] + [pre_coeffsB.get(v, Fraction(0,1)) for v in range(var_mgr.num_vars)]
        # check proportionality
        r = None
        ok = True
        for idx in range(len(vecA)):
            a = vecA[idx]; b = vecB[idx]
            if a == 0 and b == 0: continue
            if a == 0 or b == 0: ok = False; break
            cand = b / a
            if r is None: r = cand
            elif r != cand: ok = False; break
        if ok and r is not None and r > 0:
            print(f"Proportional match: B unit {j}, ratio={r}, scaleB would be {abs(pivot_val_B)}")
            # But their normalized e might differ if the pivot indices differ? Since they are proportional, first non-zero index should be same.
            # Let's check pivot indices
            print(f"  pivot A idx={pivot_idx_A}, val={pivot_val_A}")
            # find pivot for B
            for idx, val in enumerate(vecB):
                if val != 0: print(f"  pivot B idx={idx}, val={val}"); break
            found = True
            break
