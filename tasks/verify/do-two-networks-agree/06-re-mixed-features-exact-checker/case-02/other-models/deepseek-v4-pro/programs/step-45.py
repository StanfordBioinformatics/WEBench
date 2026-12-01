# WHY: Recompute output coefficient for layer 3 group 1 (A-only) directly from weights to verify.
import numpy as np
from fractions import Fraction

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

# We'll recompute the certificate manually for layer 3 group 1.
# First, need to know the pre-activation expression of A3[1] (index 1) and its scale.
# But we can just compute the final output coefficient by tracing the network? Not easily.
# Let's instead re-run the certificate builder but stop before computing output, and print the details for A3[1].

# Let's copy the previous process_layer code but with debug for a specific unit.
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
    group_map = {}
    group_first = {}
    next_gid = [0]
    
    def process_net(net, W, b, prev_units):
        units = []
        for i in range(256):
            row = W[i]; bias = b[i]
            pre_const = bias
            pre_coeffs = {}
            if is_first:
                for j, w in enumerate(row):
                    if w != 0: pre_coeffs[j] = w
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
    
    def update_outputs(units):
        for u in units:
            if u['kind'] == 2:
                gvar = g_var_of_group[u['group']]
                u['output_const'] = Fraction(0,1)
                u['output_coeffs'] = {gvar: u['scale']}
    update_outputs(A_units)
    update_outputs(B_units)
    
    return A_units, B_units

A1, B1 = process_layer(0, A_W1, A_b1, B_W1, B_b1, None, None, True)
A2, B2 = process_layer(1, A_W2, A_b2, B_W2, B_b2, A1, B1, False)
A3, B3 = process_layer(2, A_W3, A_b3, B_W3, B_b3, A2, B2, False)

# Now inspect A3[1]
u = A3[1]
print("A3[1] kind:", u['kind'], "group:", u['group'], "scale:", float(u['scale']))
print("pre_const:", u['pre_const'])
print("pre_coeffs count:", len(u['pre_coeffs']))
# Compute bounds
L = u['pre_const']
U = u['pre_const']
for vidx, c in u['pre_coeffs'].items():
    iv = var_mgr.intervals[vidx]
    if c > 0:
        L += c * iv[0]; U += c * iv[1]
    else:
        L += c * iv[1]; U += c * iv[0]
print("L:", float(L), "U:", float(U))
# Check outgoing weight
w_out = A_W4[0][1]
print("A_W4[0,1]:", w_out, "=", float(w_out))
# Contribution to output
coeff = w_out * u['scale']
print("Contribution to output:", float(coeff))
# Now check if B has any unit in the same group
gid = u['group']
# Find B units with same group
b_units_in_group = [i for i, bu in enumerate(B3) if bu['kind']==2 and bu['group']==gid]
print("B units in group", gid, ":", b_units_in_group)
# If none, then B's coefficient for this g is 0.
# Compute total B coefficient for this gvar
gvar = list(u['output_coeffs'].keys())[0]
print("gvar:", gvar)
# Compute total coefficient for this gvar in A
total_A = Fraction(0,1)
for i, au in enumerate(A3):
    if au['kind']==2 and list(au['output_coeffs'].keys())[0]==gvar:
        total_A += A_W4[0][i] * au['scale']
print("Total A coeff for gvar", gvar, ":", float(total_A))
total_B = Fraction(0,1)
for i, bu in enumerate(B3):
    if bu['kind']==2 and list(bu['output_coeffs'].keys())[0]==gvar:
        total_B += B_W4[0][i] * bu['scale']
print("Total B coeff for gvar", gvar, ":", float(total_B))
