# WHY: Debug matching for A2 unit 2 to find why no B unit matches.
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
next_gid = [0]

def process_layer1():
    group_map = {}; group_first = {}; next_gid[0] = 0
    def process_net(net, W, b):
        units = []
        for i in range(256):
            row = W[i]; bias = b[i]
            pre_const = bias; pre_coeffs = {}
            for j, w in enumerate(row):
                if w != 0: pre_coeffs[j] = w
            L = pre_const; U = pre_const
            for vidx, c in pre_coeffs.items():
                iv = var_mgr.intervals[vidx]
                if c > 0: L += c * iv[0]; U += c * iv[1]
                else: L += c * iv[1]; U += c * iv[0]
            if U <= 0:
                kind = 0; out = (Fraction(0,1), {})
            elif L >= 0:
                kind = 1; out = (pre_const, pre_coeffs.copy())
            else:
                kind = 2
                vec = [pre_const] + [pre_coeffs.get(v, Fraction(0,1)) for v in range(var_mgr.num_vars)]
                pivot_idx = None; pivot_val = None
                for idx, val in enumerate(vec):
                    if val != 0: pivot_idx = idx; pivot_val = val; break
                if pivot_idx is None:
                    kind = 0; out = (Fraction(0,1), {})
                else:
                    scale = abs(pivot_val)
                    e_tuple = tuple(v / scale for v in vec)
                    if e_tuple not in group_map:
                        gid = next_gid[0]; next_gid[0] += 1
                        group_map[e_tuple] = gid
                        group_first[gid] = (pre_const, pre_coeffs.copy(), scale)
                    else:
                        gid = group_map[e_tuple]
                    e_const = pre_const / scale
                    e_coeffs = {v: c / scale for v, c in pre_coeffs.items()}
                    var_idx, u = var_mgr.add_g(e_const, e_coeffs)
                    out = (Fraction(0,1), {var_idx: scale})
            units.append(out)
        return units
    A_units = process_net('A', A_W1, A_b1)
    B_units = process_net('B', B_W1, B_b1)
    return A_units, B_units

A1_out, B1_out = process_layer1()
print("Layer 1 done. vars:", var_mgr.num_vars)

# Now for A2 unit 2, compute pre-activation
i = 2
row = A_W2[i]; bias = A_b2[i]
pre_const = bias
pre_coeffs = {}
for j, w in enumerate(row):
    if w == 0: continue
    u_prev = A1_out[j]
    pre_const += w * u_prev[0]
    for vidx, c in u_prev[1].items():
        if vidx in pre_coeffs: pre_coeffs[vidx] += w * c
        else: pre_coeffs[vidx] = w * c
# Compute bounds
L = pre_const; U = pre_const
for vidx, c in pre_coeffs.items():
    iv = var_mgr.intervals[vidx]
    if c > 0: L += c * iv[0]; U += c * iv[1]
    else: L += c * iv[1]; U += c * iv[0]
print(f"A2[2] L={float(L):.6f}, U={float(U):.6f}")
# Build e
vec = [pre_const] + [pre_coeffs.get(v, Fraction(0,1)) for v in range(var_mgr.num_vars)]
pivot_idx = None; pivot_val = None
for idx, val in enumerate(vec):
    if val != 0: pivot_idx = idx; pivot_val = val; break
print(f"pivot idx={pivot_idx}, val={float(pivot_val)}")
scale = abs(pivot_val)
eA = tuple(v / scale for v in vec)

# Now search B layer 2 for matching e
found = False
for j in range(256):
    rowB = B_W2[j]; biasB = B_b2[j]
    pre_constB = biasB
    pre_coeffsB = {}
    for k, w in enumerate(rowB):
        if w == 0: continue
        u_prev = B1_out[k]
        pre_constB += w * u_prev[0]
        for vidx, c in u_prev[1].items():
            if vidx in pre_coeffsB: pre_coeffsB[vidx] += w * c
            else: pre_coeffsB[vidx] = w * c
    vecB = [pre_constB] + [pre_coeffsB.get(v, Fraction(0,1)) for v in range(var_mgr.num_vars)]
    pivot_idxB = None; pivot_valB = None
    for idx, val in enumerate(vecB):
        if val != 0: pivot_idxB = idx; pivot_valB = val; break
    if pivot_idxB is None: continue
    scaleB = abs(pivot_valB)
    eB = tuple(v / scaleB for v in vecB)
    if eA == eB:
        print(f"Match found at B unit {j}")
        found = True
        break
if not found:
    print("No match found.")
    # Check if any B unit has proportional z (not just same e)
    for j in range(256):
        rowB = B_W2[j]; biasB = B_b2[j]
        pre_constB = biasB
        pre_coeffsB = {}
        for k, w in enumerate(rowB):
            if w == 0: continue
            u_prev = B1_out[k]
            pre_constB += w * u_prev[0]
            for vidx, c in u_prev[1].items():
                if vidx in pre_coeffsB: pre_coeffsB[vidx] += w * c
                else: pre_coeffsB[vidx] = w * c
        # check proportionality
        r = None
        ok = True
        for idx in range(len(vec)):
            a = vec[idx]; b = vecB[idx] if idx < len(vecB) else Fraction(0,1)
            if a == 0 and b == 0: continue
            if a == 0 or b == 0: ok = False; break
            cand = b / a
            if r is None: r = cand
            elif r != cand: ok = False; break
        if ok and r is not None and r > 0:
            print(f"Proportional B unit {j}: ratio={float(r)}")
            # print their pivot vals
            print(f"  A pivot idx={pivot_idx}, val={float(pivot_val)}")
            print(f"  B pivot idx={pivot_idxB}, val={float(pivot_valB)}")
            found = True
            break
