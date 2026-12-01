# WHY: Build certificate with all non-zero units as kind 2, grouping by exact proportionality.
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

var_intervals = [(Fraction(-1,1), Fraction(1,1)) for _ in range(16)]
num_vars = 16

def process_layer(l, A_W, A_b, B_W, B_b, A_prev_out, B_prev_out, is_first):
    global num_vars
    layer_groups = {}  # e_tuple -> gid
    group_info = []    # list of (gvar, e_const, e_coeffs, u)
    
    A_outputs = []
    B_outputs = []
    
    def process_units(net, W, b, prev_out, is_A):
        outputs = []
        for i in range(256):
            row = W[i]; bias = b[i]
            const = bias
            coeffs = {}
            if is_first:
                for j, w in enumerate(row):
                    if w != 0:
                        coeffs[j] = w
            else:
                for j, w in enumerate(row):
                    if w == 0: continue
                    prev_const, prev_coeffs = prev_out[j]
                    const += w * prev_const
                    for vidx, c in prev_coeffs.items():
                        if vidx in coeffs:
                            coeffs[vidx] = coeffs[vidx] + w * c
                        else:
                            coeffs[vidx] = w * c
            # Check if all zero
            all_zero = (const == 0 and all(c == 0 for c in coeffs.values()))
            if all_zero:
                kind = 0; group = 0; scale = Fraction(1,1)
                out_const = Fraction(0,1); out_coeffs = {}
            else:
                kind = 2
                # Build vector
                vec = [const] + [coeffs.get(v, Fraction(0,1)) for v in range(num_vars)]
                # Find first non-zero
                pivot_idx = None; pivot_val = None
                for idx, val in enumerate(vec):
                    if val != 0:
                        pivot_idx = idx; pivot_val = val; break
                if pivot_idx is None:
                    # all zero, already handled
                    kind = 0; group = 0; scale = Fraction(1,1)
                    out_const = Fraction(0,1); out_coeffs = {}
                else:
                    scale = abs(pivot_val)
                    e_tuple = tuple(v / scale for v in vec)
                    if e_tuple not in layer_groups:
                        gid = len(layer_groups)
                        if gid > 511:
                            raise ValueError("Too many groups in layer")
                        layer_groups[e_tuple] = gid
                        # compute upper bound of e
                        e_const = const / scale
                        e_coeffs = {}
                        U = e_const
                        for v, c in coeffs.items():
                            coeff = c / scale
                            if coeff != 0:
                                e_coeffs[v] = coeff
                                iv = var_intervals[v]
                                if coeff > 0:
                                    U += coeff * iv[1]
                                else:
                                    U += coeff * iv[0]
                        u = max(Fraction(0,1), U)
                        gvar = num_vars
                        num_vars += 1
                        var_intervals.append((Fraction(0,1), u))
                        group_info.append((gvar, e_const, e_coeffs, u))
                    else:
                        gid = layer_groups[e_tuple]
                        gvar = group_info[gid][0]
                    group = gid
                    out_const = Fraction(0,1)
                    out_coeffs = {gvar: scale}
            outputs.append((out_const, out_coeffs))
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
        return outputs
    
    A_outputs = process_units('A', A_W, A_b, A_prev_out, True)
    B_outputs = process_units('B', B_W, B_b, B_prev_out, False)
    print(f"Layer {l+1}: groups={len(group_info)}, total vars={num_vars}")
    return A_outputs, B_outputs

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
if yA_const == yB_const and yA_coeffs == yB_coeffs:
    print("SUCCESS: Output expressions identical!")
else:
    print("FAIL: Outputs differ.")
    if yA_const != yB_const:
        print("Constant diff:", yA_const - yB_const)
    keys = set(yA_coeffs.keys()) | set(yB_coeffs.keys())
    for k in sorted(keys):
        va = yA_coeffs.get(k, Fraction(0,1))
        vb = yB_coeffs.get(k, Fraction(0,1))
        if va != vb:
            print(f" var {k}: A={float(va)}, B={float(vb)}")
            if len([...]) > 10: break
