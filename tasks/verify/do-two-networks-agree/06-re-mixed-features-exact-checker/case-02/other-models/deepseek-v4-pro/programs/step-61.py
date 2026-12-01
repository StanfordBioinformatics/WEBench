# WHY: Fix the grouping bug: pad the first unit's e tuple with zeros when comparing with later units.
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

# Certificate arrays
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
    # group_map: maps e_tuple (as tuple of Fractions, length fixed at creation) to gid
    # Also store the length of the tuple at creation.
    group_map = {}  # e_tuple -> gid
    group_first_info = {}  # gid -> (e_const, e_coeffs, scale, len_at_creation)
    group_gvar = {}  # gid -> var_idx
    
    A_units_out = []  # list of (output_const, output_coeffs)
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
            # Bounds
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
                # Build vector up to current num_vars
                vec = [pre_const] + [pre_coeffs.get(v, Fraction(0,1)) for v in range(var_mgr.num_vars)]
                pivot_idx = None; pivot_val = None
                for idx, val in enumerate(vec):
                    if val != 0:
                        pivot_idx = idx; pivot_val = val; break
                if pivot_idx is None:
                    kind = 0
                    out_const = Fraction(0,1)
                    out_coeffs = {}
                    group = 0
                    scale = Fraction(1,1)
                else:
                    scale = abs(pivot_val)
                    new_e = tuple(v / scale for v in vec)
                    # Search for matching existing group
                    gid = None
                    for e_existing, egid in group_map.items():
                        # compare: new_e must match e_existing padded with zeros
                        ok = True
                        for idx, val in enumerate(new_e):
                            if idx < len(e_existing):
                                if val != e_existing[idx]:
                                    ok = False
                                    break
                            else:
                                if val != 0:
                                    ok = False
                                    break
                        # Also check if e_existing has extra indices beyond len(new_e) - they must be 0, but new_e doesn't have them, so that's fine (they are 0 in z')
                        # Actually, if e_existing has length > len(new_e), the extra variables are not present in new_e, meaning z' has 0 coefficient for them. That's fine.
                        # But we also need to check that for indices beyond len(new_e), e_existing[idx] must be 0? No, e_existing may have non-zero coefficients for variables that were added later. But those variables correspond to g vars created after the first unit. For a later unit, those variables are present in its vector (since we go up to current num_vars). So new_e always has length = current num_vars+1. The first unit's e length is <= current num_vars+1. So we only need to compare up to len(new_e). The extra length of e_existing beyond len(new_e) can't happen because new_e is at least as long as e_existing? Actually, e_existing was created at an earlier time with smaller num_vars. So len(e_existing) = old_num_vars+1. len(new_e) = current_num_vars+1 >= old_num_vars+1. So new_e is longer or equal. So we just compare up to len(new_e), with e_existing padded with zeros for indices >= len(e_existing). That's what the loop does.
                        if ok:
                            gid = egid
                            break
                    if gid is None:
                        # Create new group
                        gid = next_gid
                        next_gid += 1
                        if gid > 511:
                            raise ValueError("Too many groups")
                        group_map[new_e] = gid
                        e_const = pre_const / scale
                        e_coeffs = {v: c / scale for v, c in pre_coeffs.items()}
                        var_idx, u = var_mgr.add_g(e_const, e_coeffs)
                        group_first_info[gid] = (e_const, e_coeffs, scale, len(new_e))
                        group_gvar[gid] = var_idx
                    group = gid
                    out_const = Fraction(0,1)
                    out_coeffs = {group_gvar[gid]: scale}
            units_out.append((out_const, out_coeffs))
            # Record certificate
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
    
    print(f"Layer {l+1}: groups created this layer = {len(group_map)}, total groups = {next_gid}, vars = {var_mgr.num_vars}")
    # Check for A-only/B-only groups in this layer
    A_groups = set()
    B_groups = set()
    for i, u in enumerate(A_units_out):
        if u[1]:  # kind 2
            gvar = list(u[1].keys())[0]
            # find gid from gvar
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
        print(f"  Only A: {len(only_A)}, Only B: {len(only_B)}")
        for gid in list(only_A)[:3]:
            # print which A units are in this group
            units = [i for i, u in enumerate(A_units_out) if u[1] and list(u[1].keys())[0] == group_gvar[gid]]
            print(f"    gid {gid}: A units {units}")
        for gid in list(only_B)[:3]:
            units = [i for i, u in enumerate(B_units_out) if u[1] and list(u[1].keys())[0] == group_gvar[gid]]
            print(f"    gid {gid}: B units {units}")
    
    return A_units_out, B_units_out

A1_out, B1_out = process_layer(0, A_W1, A_b1, B_W1, B_b1, None, None, True)
A2_out, B2_out = process_layer(1, A_W2, A_b2, B_W2, B_b2, A1_out, B1_out, False)
A3_out, B3_out = process_layer(2, A_W3, A_b3, B_W3, B_b3, A2_out, B2_out, False)

# Compute final output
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
