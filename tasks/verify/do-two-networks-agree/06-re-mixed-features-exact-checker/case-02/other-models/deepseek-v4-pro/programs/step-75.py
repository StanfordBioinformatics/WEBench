# WHY: Find matching B2 unit for A2[2] by comparing full e tuples.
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
B_W1 = to_frac(W['B_W1']); B_b1 = to_frac(W['B_b1'])
B_W2 = to_frac(W['B_W2']); B_b2 = to_frac(W['B_b2'])

# Build layer 1 outputs as in the successful layer 1 grouping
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

def process_layer1():
    group_map = {}
    next_gid = [0]
    group_gvar = {}
    A_out = []
    B_out = []
    for net, W, b, out_list in [('A', A_W1, A_b1, A_out), ('B', B_W1, B_b1, B_out)]:
        for i in range(256):
            row = W[i]; bias = b[i]
            pre_const = bias
            pre_coeffs = {}
            for j, w in enumerate(row):
                if w != 0: pre_coeffs[j] = w
            L = pre_const; U = pre_const
            for vidx, c in pre_coeffs.items():
                iv = var_mgr.intervals[vidx]
                if c > 0: L += c * iv[0]; U += c * iv[1]
                else: L += c * iv[1]; U += c * iv[0]
            if U <= 0:
                out_list.append((Fraction(0,1), {}))
            elif L >= 0:
                out_list.append((pre_const, pre_coeffs.copy()))
            else:
                vec = [pre_const] + [pre_coeffs.get(v, Fraction(0,1)) for v in range(var_mgr.num_vars)]
                pivot_idx = None; pivot_val = None
                for idx, val in enumerate(vec):
                    if val != 0: pivot_idx = idx; pivot_val = val; break
                scale = abs(pivot_val)
                e_tuple = tuple(v / scale for v in vec)
                if e_tuple not in group_map:
                    gid = next_gid[0]; next_gid[0] += 1
                    group_map[e_tuple] = gid
                    e_const = pre_const / scale
                    e_coeffs = {v: c / scale for v, c in pre_coeffs.items()}
                    gvar, u = var_mgr.add_g(e_const, e_coeffs)
                    group_gvar[gid] = gvar
                else:
                    gid = group_map[e_tuple]
                out_list.append((Fraction(0,1), {group_gvar[gid]: scale}))
    return A_out, B_out, var_mgr.num_vars

A1_out, B1_out, num_vars_L1 = process_layer1()
print("Layer 1 done, vars:", num_vars_L1)

# Now compute pre-activation of A2[2] and all B2 units
def get_pre(net, i, W2, b2, prev_out):
    row = W2[i]; bias = b2[i]
    pre_const = bias
    pre_coeffs = {}
    for j, w in enumerate(row):
        if w == 0: continue
        u_const, u_coeffs = prev_out[j]
        pre_const += w * u_const
        for vidx, c in u_coeffs.items():
            if vidx in pre_coeffs: pre_coeffs[vidx] += w * c
            else: pre_coeffs[vidx] = w * c
    # bounds
    L = pre_const; U = pre_const
    for vidx, c in pre_coeffs.items():
        iv = var_mgr.intervals[vidx]
        if c > 0: L += c * iv[0]; U += c * iv[1]
        else: L += c * iv[1]; U += c * iv[0]
    vec = [pre_const] + [pre_coeffs.get(v, Fraction(0,1)) for v in range(num_vars_L1)]
    # find pivot
    pivot_idx = None; pivot_val = None
    for idx, val in enumerate(vec):
        if val != 0: pivot_idx = idx; pivot_val = val; break
    if pivot_idx is None:
        return None, None, None
    scale = abs(pivot_val)
    e_tuple = tuple(v / scale for v in vec)
    return pre_const, pre_coeffs, e_tuple, scale, L, U

eA, scaleA, LA, UA = get_pre('A', 2, A_W2, A_b2, A1_out)[2:]
print(f"A2[2]: L={float(LA)}, U={float(UA)}")
print(f"scale={float(scaleA)}")
print(f"e tuple length={len(eA)}")
print("e tuple first 10:", [float(v) for v in eA[:10]])

# Search B2
found = False
for i in range(256):
    res = get_pre('B', i, B_W2, B_b2, B1_out)
    if res[0] is None: continue
    eB = res[2]
    if eA == eB:
        print(f"Match B2 unit {i}")
        found = True
        break
if not found:
    print("No exact match. Searching for proportional...")
    for i in range(256):
        row = B_W2[i]; bias = B_b2[i]
        pre_const = bias
        pre_coeffs = {}
        for j, w in enumerate(row):
            if w == 0: continue
            u_const, u_coeffs = B1_out[j]
            pre_const += w * u_const
            for vidx, c in u_coeffs.items():
                if vidx in pre_coeffs: pre_coeffs[vidx] += w * c
                else: pre_coeffs[vidx] = w * c
        # check proportionality with A2[2]'s pre_const and pre_coeffs
        # get A2[2] pre
        pre_constA, pre_coeffsA, _, _, _, _ = get_pre('A', 2, A_W2, A_b2, A1_out)
        ratio = None
        ok = True
        # compare constants
        if pre_constA == 0 and pre_const == 0:
            pass
        elif pre_constA == 0 or pre_const == 0:
            ok = False
        else:
            r = pre_const / pre_constA
            if r <= 0: ok = False
            else: ratio = r
        if ok:
            all_vars = set(pre_coeffsA.keys()) | set(pre_coeffs.keys())
            for v in all_vars:
                ca = pre_coeffsA.get(v, Fraction(0,1))
                cb = pre_coeffs.get(v, Fraction(0,1))
                if ca == 0 and cb == 0: continue
                if ca == 0 or cb == 0: ok = False; break
                r = cb / ca
                if ratio is None: ratio = r
                elif ratio != r: ok = False; break
        if ok and ratio is not None and ratio > 0:
            print(f"Proportional B2 unit {i}, ratio={float(ratio)}")
            # print bounds
            LB = pre_const; UB = pre_const
            for vidx, c in pre_coeffs.items():
                iv = var_mgr.intervals[vidx]
                if c > 0: LB += c * iv[0]; UB += c * iv[1]
                else: LB += c * iv[1]; UB += c * iv[0]
            print(f"  L={float(LB)}, U={float(UB)}")
            found = True
            break
    if not found:
        print("No proportional match either.")
