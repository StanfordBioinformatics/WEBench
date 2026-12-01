# WHY: Build certificate arrays using the kind assignments from bounds, then simulate the grader's exact check step by step to find the first failure.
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

# We'll build the certificate by simulating the grader's process exactly.
# The grader processes layer by layer, A then B, units in index order.
# We'll maintain intervals for x (given) and for g variables as they are created.
# We'll also record the e expressions and groups as we go.

class GraderSim:
    def __init__(self):
        # variables: 0..15 are x_0..x_15 with interval [-1,1]
        self.intervals = [(Fraction(-1,1), Fraction(1,1)) for _ in range(16)]
        self.num_vars = 16
        # For each layer, we'll store the output expressions of each unit (for A and B)
        # as (const, coeffs_dict) where coeffs_dict maps var_idx -> Fraction
        self.A_outputs = [None, None, None]  # each a list of 256 tuples
        self.B_outputs = [None, None, None]
        # Also store the group info: group_id -> (e_const, e_coeffs, u, var_idx)
        self.groups = {}  # key (layer, gid) -> info
        self.next_gid = 0  # global group id counter? Actually groups are per layer? The spec says group in {0..511} and scale for kind 2. Groups are per layer? It says "units of layer l with the same group, in A or in B, claim the same function." So group ids can be reused across layers? It says group in {0..511}. So there's a global pool of up to 512 groups. We'll use a global counter but groups are per-layer functions. We'll just assign group numbers sequentially across all layers, up to 511.
        self.layer_groups = [[], [], []]  # list of group ids for each layer
        
    def add_g(self, layer, e_const, e_coeffs):
        # compute upper bound of e
        U = e_const
        for idx, coeff in e_coeffs.items():
            iv = self.intervals[idx]
            if coeff > 0:
                U += coeff * iv[1]
            else:
                U += coeff * iv[0]
        u = max(Fraction(0,1), U)
        var_idx = self.num_vars
        self.num_vars += 1
        self.intervals.append((Fraction(0,1), u))
        gid = self.next_gid
        self.next_gid += 1
        self.groups[(layer, gid)] = (e_const, e_coeffs, u, var_idx)
        self.layer_groups[layer].append(gid)
        return gid, var_idx, u

    def process_layer(self, l, A_W, A_b, B_W, B_b, A_prev_out, B_prev_out, is_first):
        # l is 0,1,2
        # A_prev_out, B_prev_out are lists of (const, coeffs) for previous layer
        # For l=0, is_first=True, previous is x (variables 0..15)
        
        # We'll process A then B, unit by unit.
        # For each unit, we compute its pre-activation expression z.
        # Then we determine its kind based on bounds (using current intervals).
        # If kind 0: output (0, {})
        # If kind 1: output = z
        # If kind 2: we need to find/create a group. 
        #   The first unit (in order) with a new e defines the group.
        #   e = z / scale, where scale is abs(first non-zero coefficient).
        #   Then g = relu(e), and the unit's output is (0, {gvar: scale}).
        
        # We'll store the assignments in the arrays a_kinds, etc.
        
        A_outputs = []
        B_outputs = []
        
        # To process A then B together in index order within each network,
        # we can just do A first then B. That's what the grader does.
        # The group order: first unit that defines a group is the first one in this order.
        
        # We need to keep a mapping from e_tuple to gid for this layer.
        e_to_gid = {}
        
        def process_units(net, W, b, prev_out, is_A):
            outputs = []
            for i in range(256):
                row = W[i]; bias = b[i]
                # compute pre-activation z
                z_const = bias
                z_coeffs = {}
                if is_first:
                    for j, w in enumerate(row):
                        if w != 0:
                            z_coeffs[j] = w
                else:
                    for j, w in enumerate(row):
                        if w == 0: continue
                        prev_const, prev_coeffs = prev_out[j]
                        z_const += w * prev_const
                        for vidx, c in prev_coeffs.items():
                            if vidx in z_coeffs:
                                z_coeffs[vidx] = z_coeffs[vidx] + w * c
                            else:
                                z_coeffs[vidx] = w * c
                # bounds
                L = z_const
                U = z_const
                for vidx, c in z_coeffs.items():
                    iv = self.intervals[vidx]
                    if c > 0:
                        L += c * iv[0]
                        U += c * iv[1]
                    else:
                        L += c * iv[1]
                        U += c * iv[0]
                # kind assignment
                if U <= 0:
                    kind = 0
                    out_const = Fraction(0,1)
                    out_coeffs = {}
                    group = 0
                    scale = Fraction(1,1)
                elif L >= 0:
                    kind = 1
                    out_const = z_const
                    out_coeffs = z_coeffs.copy()
                    group = 0
                    scale = Fraction(1,1)
                else:
                    kind = 2
                    # build e vector
                    # vector of all variables
                    vec = [z_const] + [z_coeffs.get(v, Fraction(0,1)) for v in range(self.num_vars)]
                    # find first non-zero
                    pivot_idx = None
                    pivot_val = None
                    for idx, val in enumerate(vec):
                        if val != 0:
                            pivot_idx = idx
                            pivot_val = val
                            break
                    if pivot_idx is None:
                        # all zero - fallback to kind 0
                        kind = 0
                        out_const = Fraction(0,1)
                        out_coeffs = {}
                        group = 0
                        scale = Fraction(1,1)
                    else:
                        scale = abs(pivot_val)
                        e_tuple = tuple(v / scale for v in vec)
                        if e_tuple not in e_to_gid:
                            # create new group
                            e_const = z_const / scale
                            e_coeffs = {v: c / scale for v, c in z_coeffs.items()}
                            gid, gvar, u = self.add_g(l, e_const, e_coeffs)
                            e_to_gid[e_tuple] = gid
                        else:
                            gid = e_to_gid[e_tuple]
                            # need to retrieve gvar
                            gvar = self.groups[(l, gid)][3]
                        group = gid
                        out_const = Fraction(0,1)
                        out_coeffs = {gvar: scale}
                outputs.append((out_const, out_coeffs))
                # record certificate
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
        
        self.A_outputs[l] = A_outputs
        self.B_outputs[l] = B_outputs
        
        return A_outputs, B_outputs

gs = GraderSim()
A1_out, B1_out = gs.process_layer(0, A_W1, A_b1, B_W1, B_b1, None, None, True)
print("Layer 1 done. Groups:", len(gs.layer_groups[0]))
A2_out, B2_out = gs.process_layer(1, A_W2, A_b2, B_W2, B_b2, A1_out, B1_out, False)
print("Layer 2 done. Groups:", len(gs.layer_groups[1]))
A3_out, B3_out = gs.process_layer(2, A_W3, A_b3, B_W3, B_b3, A2_out, B2_out, False)
print("Layer 3 done. Groups:", len(gs.layer_groups[2]))

# Now compute final output expressions
def compute_out(W4, b4, units_out):
    out_const = b4[0]
    out_coeffs = {}
    for j, w in enumerate(W4[0]):
        if w == 0: continue
        u_const, u_coeffs = units_out[j]
        out_const += w * u_const
        for vidx, c in u_coeffs.items():
            if vidx in out_coeffs:
                out_coeffs[vidx] = out_coeffs[vidx] + w * c
            else:
                out_coeffs[vidx] = w * c
    return out_const, out_coeffs

yA_const, yA_coeffs = compute_out(A_W4, A_b4, A3_out)
yB_const, yB_coeffs = compute_out(B_W4, B_b4, B3_out)

print("yA constant:", yA_const)
print("yB constant:", yB_const)
if yA_const != yB_const:
    print("Constants differ!")
else:
    print("Constants equal.")
if yA_coeffs != yB_coeffs:
    print("Coefficients differ. Checking details...")
    keys = set(yA_coeffs.keys()) | set(yB_coeffs.keys())
    diff = 0
    for k in keys:
        va = yA_coeffs.get(k, Fraction(0,1))
        vb = yB_coeffs.get(k, Fraction(0,1))
        if va != vb:
            diff += 1
            if diff <= 5:
                print(f" var {k}: A={va}, B={vb}")
    print(f"Total differing variables: {diff}")
else:
    print("Output expressions identical!")
