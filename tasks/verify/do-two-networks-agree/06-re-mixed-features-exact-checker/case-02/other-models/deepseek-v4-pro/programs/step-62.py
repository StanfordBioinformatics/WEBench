# WHY: Build certificate using exact grouping with proper zero-padding for e tuples.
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

a_kinds = np.zeros((3,256), dtype=np.float64)
a_groups = np.zeros((3,256), dtype=np.float64)
a_scales = np.ones((3,256), dtype=np.float64)
b_kinds = np.zeros((3,256), dtype=np.float64)
b_groups = np.zeros((3,256), dtype=np.float64)
b_scales = np.ones((3,256), dtype=np.float64)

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
next_gid = 0

def process_layer(l, A_W, A_b, B_W, B_b, A_prev, B_prev, is_first):
    global next_gid
    group_map = {}  # e_tuple -> gid (e_tuple length is the number of variables at creation time + 1)
    group_gvar = {}  # gid -> var_idx
    group_first_info = {}  # gid -> (e_const, e_coeffs, scale)
    
    A_units_out = []
    B_units_out = []
    
    def process_units(net, W, b, prev_units, is_A):
        units_out = []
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
                    pre_const += w * u_prev[0]
                    for vidx, c in u_prev[1].items():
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
                out_const = Fraction(0,1)
                out_coeffs = {}
                group = 0
                scale = Fraction(1,1)
            elif L >= 0:
                kind = 1
                out_const = pre_const
                out_coeffs = pre_coeffs.copy()
                group = 0
                scale = Fraction(1,1)
            else:
                kind = 2
                vec = [pre_const] + [pre_coeffs.get(v, Fraction(0,1)) for v in range(var_mgr.num_vars)]
                pivot_idx = None
                pivot_val = None
                for idx, val in enumerate(vec):
                    if val != 0:
                        pivot_idx = idx
                        pivot_val = val
                        break
                if pivot_idx is None:
                    kind = 0
                    out_const = Fraction(0,1)
                    out_coeffs = {}
                    group = 0
                    scale = Fraction(1,1)
                else:
                    scale = abs(pivot_val)
                    new_e = tuple(v / scale for v in vec)
                    gid = None
                    for e_existing, egid in group_map.items():
                        # Compare: e_existing may be shorter. Pad e_existing with zeros up to len(new_e)
                        match = True
                        for idx in range(len(new_e)):
                            v_existing = e_existing[idx] if idx < len(e_existing) else Fraction(0,1)
                            if new_e[idx] != v_existing:
                                match = False
                                break
                        if match:
                            gid = egid
                            break
                    if gid is None:
                        gid = next_gid
                        next_gid += 1
                        if gid > 511:
                            raise ValueError("Too many groups")
                        group_map[new_e] = gid
                        e_const = pre_const / scale
                        e_coeffs = {v: c / scale for v, c in pre_coeffs.items()}
                        var_idx, u = var_mgr.add_g(e_const, e_coeffs)
                        group_gvar[gid] = var_idx
                        group_first_info[gid] = (e_const, e_coeffs, scale)
                    group = gid
                    out_const = Fraction(0,1)
                    out_coeffs = {group_gvar[gid]: scale}
            units_out.append((out_const, out_coeffs))
            if is_A:
                a_kinds[l, i] = float(kind)
                if kind == 2:
                    a_groups[l, i] = float(group)
                    a_scales[l, i] = float(scale)
            else:
                b_kinds[l, i] = float(kind)
                if kind == 2:
                    b_groups[l, i] = float(group)
                    b_scales[l, i] = float(scale)
        return units_out
    
    A_units_out = process_units('A', A_W, A_b, A_prev, True)
    B_units_out = process_units('B', B_W, B_b, B_prev, False)
    
    print(f"Layer {l+1}: groups created this layer = {len(group_map)}, total groups so far = {next_gid}, vars = {var_mgr.num_vars}")
    # Check A-only/B-only
    A_groups = set()
    B_groups = set()
    for i, u in enumerate(A_units_out):
        if u[1]:
            gvar = list(u[1].keys())[0]
            for gid, gv in group_gvar.items():
                if gv == gvar:
                    A_groups.add(gid)
                    break
    for i, u in enumerate(B_units_out):
        if u[1]:
            gvar = list(u[1].keys())[0]
            for gid, gv in group_gvar.items():
                if gv == gvar:
                    B_groups.add(gid)
                    break
    only_A = A_groups - B_groups
    only_B = B_groups - A_groups
    if only_A or only_B:
        print(f"  Only A groups: {len(only_A)}, Only B groups: {len(only_B)}")
    return A_units_out, B_units_out

A1_out, B1_out = process_layer(0, A_W1, A_b1, B_W1, B_b1, None, None, True)
A2_out, B2_out = process_layer(1, A_W2, A_b2, B_W2, B_b2, A1_out, B1_out, False)
A3_out, B3_out = process_layer(2, A_W3, A_b3, B_W3, B_b3, A2_out, B2_out, False)

def compute_output(W4, b4, units_out):
    const = b4[0]
    coeffs = {}
    for j, w in enumerate(W4[0]):
        if w == 0: continue
        u_const, u_coeffs = units_out[j]
        const += w * u_const
        for vidx, c in u_coeffs.items():
            if vidx in coeffs:
                coeffs[vidx] = coeffs[vidx] + w * c
            else:
                coeffs[vidx] = w * c
    return const, coeffs

yA_const, yA_coeffs = compute_output(A_W4, A_b4, A3_out)
yB_const, yB_coeffs = compute_output(B_W4, B_b4, B3_out)

print("yA constant:", yA_const)
print("yB constant:", yB_const)
if yA_const != yB_const:
    print("Constant diff:", yA_const - yB_const)
if yA_coeffs != yB_coeffs:
    keys = set(yA_coeffs.keys()) | set(yB_coeffs.keys())
    diff_count = 0
    for k in sorted(keys):
        va = yA_coeffs.get(k, Fraction(0,1))
        vb = yB_coeffs.get(k, Fraction(0,1))
        if va != vb:
            diff_count += 1
            if diff_count <= 10:
                print(f" var {k}: A={float(va)}, B={float(vb)}")
    print(f"Total differing vars: {diff_count}")
else:
    print("Output expressions identical!")
