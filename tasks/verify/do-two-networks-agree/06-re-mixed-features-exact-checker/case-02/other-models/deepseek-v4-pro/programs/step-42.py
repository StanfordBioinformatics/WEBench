# WHY: Debug layer 2 group 1 (A unit 2) to see its pre-activation expression and search for a matching B unit.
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

# Build layer 1 outputs exactly as in previous code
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

# Layer 1 processing
def process_layer1():
    group_map = {}
    group_first = {}
    group_units = defaultdict(list)
    next_gid = [0]
    
    def process_net(net, W, b):
        units = []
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
                    group_units[gid].append((net, i, scale))
                    output_const = Fraction(0,1); output_coeffs = {}
            units.append({'kind': kind, 'group': group, 'scale': scale,
                         'output_const': output_const, 'output_coeffs': output_coeffs})
        return units
    A_units = process_net('A', A_W1, A_b1)
    B_units = process_net('B', B_W1, B_b1)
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
    return A_units, B_units

A1, B1 = process_layer1()
print("Layer 1 done. Vars:", var_mgr.num_vars)

# Now layer 2 for a specific A unit (index 2)
i = 2
row = A_W2[i]; bias = A_b2[i]
pre_const = bias
pre_coeffs = {}
for j, w in enumerate(row):
    if w == 0: continue
    u_prev = A1[j]
    pre_const += w * u_prev['output_const']
    for vidx, c in u_prev['output_coeffs'].items():
        if vidx in pre_coeffs:
            pre_coeffs[vidx] = pre_coeffs[vidx] + w * c
        else:
            pre_coeffs[vidx] = w * c
print("A2 unit 2 pre_const:", pre_const)
print("pre_coeffs keys:", len(pre_coeffs))
# Build vector
vec = [pre_const] + [pre_coeffs.get(v, Fraction(0,1)) for v in range(var_mgr.num_vars)]
# Find pivot
for idx, val in enumerate(vec):
    if val != 0:
        pivot_idx = idx; pivot_val = val
        print(f"pivot idx={idx}, val={val}")
        break
e_vec = tuple(v / pivot_val for v in vec)
print("e_vec length:", len(e_vec))
# Now search for a B unit with same e_vec
for j in range(256):
    rowB = B_W2[j]; biasB = B_b2[j]
    pre_constB = biasB
    pre_coeffsB = {}
    for k, w in enumerate(rowB):
        if w == 0: continue
        u_prev = B1[k]
        pre_constB += w * u_prev['output_const']
        for vidx, c in u_prev['output_coeffs'].items():
            if vidx in pre_coeffsB:
                pre_coeffsB[vidx] = pre_coeffsB[vidx] + w * c
            else:
                pre_coeffsB[vidx] = w * c
    # compute bounds and kind
    LB = pre_constB; UB = pre_constB
    for vidx, c in pre_coeffsB.items():
        iv = var_mgr.intervals[vidx]
        if c > 0: LB += c * iv[0]; UB += c * iv[1]
        else: LB += c * iv[1]; UB += c * iv[0]
    if UB <= 0 or LB >= 0: continue  # not kind 2
    vecB = [pre_constB] + [pre_coeffsB.get(v, Fraction(0,1)) for v in range(var_mgr.num_vars)]
    for idx, val in enumerate(vecB):
        if val != 0: pivotB_idx = idx; pivotB_val = val; break
    scaleB = abs(pivotB_val)
    e_vecB = tuple(v / scaleB for v in vecB)
    if e_vec == e_vecB:
        print(f"Match found: B unit {j}")
        break
else:
    print("No match found for A2 unit 2")
    # Maybe the B unit has a different normalized vector because the pivot might be negative? The scale is abs(pivot_val). So e_vec uses pivot_val with sign? Actually e = z / s, where s is scale >0. So if pivot_val is negative, s = -pivot_val, and e = z / s = z / (-pivot_val) = - (z / pivot_val). My e_vec is z / pivot_val (without sign change). So if pivot_val is negative, my e_vec is not the correct e. In the certificate, scale is positive (since it's a scale). So if pivot_val is negative, the first non-zero coefficient in z is negative. Then scale = -pivot_val >0, and e = z / scale = z / (-pivot_val). That means e = - (z / pivot_val). My e_vec used v / scale? I computed scale = abs(pivot_val), then e_tuple = tuple(v / scale). That is correct! Because scale = abs(pivot_val). So e = z / scale. If pivot_val is negative, scale = -pivot_val, so e = z / (-pivot_val). My e_tuple uses v / scale = v / abs(pivot_val). That's exactly e. So it should be correct.
    # But maybe I need to use pivot_val itself to normalize? Actually the certificate says: "The first one, with pre-activation expression z and scale s, defines e[l, k] = z / s." So e = z / s. So my e_tuple is correct.
    # Let's check if there is a B unit with same e but maybe its kind is not 2 because my bounds are wrong? Let's print the bounds.
    print("Checking all B units for exact e match...")
    for j in range(256):
        rowB = B_W2[j]; biasB = B_b2[j]
        pre_constB = biasB
        pre_coeffsB = {}
        for k, w in enumerate(rowB):
            if w == 0: continue
            u_prev = B1[k]
            pre_constB += w * u_prev['output_const']
            for vidx, c in u_prev['output_coeffs'].items():
                if vidx in pre_coeffsB: pre_coeffsB[vidx] += w * c
                else: pre_coeffsB[vidx] = w * c
        vecB = [pre_constB] + [pre_coeffsB.get(v, Fraction(0,1)) for v in range(var_mgr.num_vars)]
        # find first non-zero
        pivotB_val = None
        for idx, val in enumerate(vecB):
            if val != 0: pivotB_val = val; break
        if pivotB_val is None: continue
        scaleB = abs(pivotB_val)
        e_vecB = tuple(v / scaleB for v in vecB)
        if e_vec == e_vecB:
            print(f"  B unit {j}: e_vec matches! pivot_val={pivotB_val}, scale={scaleB}")
            # check bounds
            LB = pre_constB; UB = pre_constB
            for vidx, c in pre_coeffsB.items():
                iv = var_mgr.intervals[vidx]
                if c > 0: LB += c * iv[0]; UB += c * iv[1]
                else: LB += c * iv[1]; UB += c * iv[0]
            print(f"    L={LB}, U={UB} -> kind={'0' if UB<=0 else '1' if LB>=0 else '2'}")
