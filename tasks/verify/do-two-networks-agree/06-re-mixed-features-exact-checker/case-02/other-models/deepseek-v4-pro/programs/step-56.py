# WHY: verify that my pre-activation expression for A3[1] matches actual network evaluation at a random point.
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

# Random point
np.random.seed(99)
x_float = np.random.uniform(-1, 1, 16)
x = [Fraction.from_float(v) for v in x_float]

# Actual network forward
def relu(z):
    return z if z > 0 else Fraction(0,1)

def forward_layer1(W1,b1,x):
    h = []
    for i in range(256):
        z = b1[i]
        row = W1[i]
        for j in range(16):
            z += row[j] * x[j]
        h.append(relu(z))
    return h
def forward_layer2(W2,b2,h1):
    h = []
    for i in range(256):
        z = b2[i]
        row = W2[i]
        for j in range(256):
            z += row[j] * h1[j]
        h.append(relu(z))
    return h

h1 = forward_layer1(A_W1, A_b1, x)
h2 = forward_layer2(A_W2, A_b2, h1)

# Now compute pre-activation of A3[1] directly
z_actual = A_b3[1]
row3 = A_W3[1]
for j in range(256):
    z_actual += row3[j] * h2[j]
print("Actual pre-activation:", z_actual, "=", float(z_actual))

# Now compute using my expression from certificate builder.
# I need to reconstruct the output expressions of layer 2 from my certificate.
# But I don't have them saved. Let's rebuild quickly with the same VarManager.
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
    return A_units, B_units

A1_units, _ = process_layer(0, A_W1, A_b1, B_W1, B_b1, None, None, True)
A2_units, _ = process_layer(1, A_W2, A_b2, B_W2, B_b2, A1_units, None, False)

# Now compute pre-activation of A3[1] using A2_units output expressions
i = 1
row = A_W3[i]; bias = A_b3[i]
pre_const = bias
pre_coeffs = {}
for j, w in enumerate(row):
    if w == 0: continue
    u = A2_units[j]
    pre_const += w * u['output_const']
    for vidx, c in u['output_coeffs'].items():
        if vidx in pre_coeffs: pre_coeffs[vidx] += w * c
        else: pre_coeffs[vidx] = w * c

# Evaluate this expression at the actual x and actual g values
# First, compute the actual g values from layer 1.
# g = relu(e). We need the e expressions for each group.
# But we don't have the mapping from gvar to e expression easily.
# Alternatively, we can just evaluate the pre-activation using the original network and compare to the expression evaluated with the actual g values from the original network.
# Let's compute the actual g values: For each layer 1 group, its g = relu(z_first / scale_first) where z_first is the pre-activation of the first unit in that group.
# But we can just compute h1, then for each kind-2 unit in layer 1, its output is scale * g. So g = output / scale.
# Let's compute g values from h1.
# First, identify which layer 1 units are kind 2 and their groups.
g_values = {}  # gvar -> Fraction
for i, u in enumerate(A1_units):
    if u['kind'] == 2:
        gvar = list(u['output_coeffs'].keys())[0]
        scale = u['scale']
        g = h1[i] / scale
        g_values[gvar] = g
# Now evaluate pre_const + sum pre_coeffs * var
# Variables: x (0..15) and g vars (16..)
# pre_coeffs maps var_idx -> coeff
val = pre_const
for vidx, c in pre_coeffs.items():
    if vidx < 16:
        val += c * x[vidx]
    else:
        val += c * g_values[vidx]
print("Expression evaluated:", val, "=", float(val))
print("Match:", val == z_actual)
