# WHY: Use MILP to find the maximum difference between the two networks over the box. If max |y_A - y_B| > 1, we can extract a counterexample.
import numpy as np
from fractions import Fraction as Frac
import math

# Load arrays
arrays = {k: W[k] for k in W.keys()}
max_denom = 1
for arr in arrays.values():
    for val in arr.flatten():
        if val == 0: continue
        n, d = float(val).as_integer_ratio()
        if d > max_denom: max_denom = d
M = max_denom

def to_int(val):
    if val == 0: return 0
    n, d = float(val).as_integer_ratio()
    return n * (M // d)

def mat_to_int(mat): return [[to_int(mat[i,j]) for j in range(mat.shape[1])] for i in range(mat.shape[0])]
def vec_to_int(vec): return [to_int(vec[i]) for i in range(vec.shape[0])]

A_W1_i = mat_to_int(arrays['A_W1']); A_b1_i = vec_to_int(arrays['A_b1'])
A_W2_i = mat_to_int(arrays['A_W2']); A_b2_i = vec_to_int(arrays['A_b2'])
A_W3_i = mat_to_int(arrays['A_W3']); A_b3_i = vec_to_int(arrays['A_b3'])
A_W4_i = mat_to_int(arrays['A_W4']); A_b4_i = vec_to_int(arrays['A_b4'])
B_W1_i = mat_to_int(arrays['B_W1']); B_b1_i = vec_to_int(arrays['B_b1'])
B_W2_i = mat_to_int(arrays['B_W2']); B_b2_i = vec_to_int(arrays['B_b2'])
B_W3_i = mat_to_int(arrays['B_W3']); B_b3_i = vec_to_int(arrays['B_b3'])
B_W4_i = mat_to_int(arrays['B_W4']); B_b4_i = vec_to_int(arrays['B_b4'])

# Compute bounds for each unit in both networks to use as big-M.
# We already have bounds from earlier? We'll recompute quickly using interval arithmetic.
# Since we only need bounds for big-M, we can use loose bounds by propagating intervals.

def interval_forward(Ws, bs):
    # Ws: list of weight matrices (int scaled by M)
    # bs: list of bias vectors (int scaled by M)
    # Returns list of (L, U) for each layer pre-activation (as Fractions of actual values)
    L = []
    U = []
    # Layer 1
    L1 = []; U1 = []
    for i in range(256):
        w = Ws[0][i]; b = bs[0][i]
        sum_abs = sum(abs(wj) for wj in w)
        L_int = b - sum_abs; U_int = b + sum_abs
        L1.append(Frac(L_int, M))
        U1.append(Frac(U_int, M))
    L.append(L1); U.append(U1)
    # Layer 2
    L2 = []; U2 = []
    for i in range(256):
        w = Ws[1][i]; b = bs[1][i]
        const = Frac(b, M)
        L_expr = const; U_expr = const
        for j in range(256):
            w_frac = Frac(w[j], M)
            if w_frac > 0:
                U_expr += w_frac * max(Frac(0,1), U1[j])  # relu output upper bound
                L_expr += w_frac * 0  # relu output lower bound is 0
            elif w_frac < 0:
                U_expr += w_frac * 0
                L_expr += w_frac * max(Frac(0,1), U1[j])
        L2.append(L_expr); U2.append(U_expr)
    L.append(L2); U.append(U2)
    # Layer 3
    L3 = []; U3 = []
    for i in range(256):
        w = Ws[2][i]; b = bs[2][i]
        const = Frac(b, M)
        L_expr = const; U_expr = const
        for j in range(256):
            w_frac = Frac(w[j], M)
            if w_frac > 0:
                U_expr += w_frac * max(Frac(0,1), U2[j])
                L_expr += w_frac * 0
            elif w_frac < 0:
                U_expr += w_frac * 0
                L_expr += w_frac * max(Frac(0,1), U2[j])
        L3.append(L_expr); U3.append(U_expr)
    L.append(L3); U.append(U3)
    # Output
    w = Ws[3][0]; b = bs[3][0]
    const = Frac(b, M)
    L_out = const; U_out = const
    for j in range(256):
        w_frac = Frac(w[j], M)
        if w_frac > 0:
            U_out += w_frac * max(Frac(0,1), U3[j])
            L_out += w_frac * 0
        elif w_frac < 0:
            U_out += w_frac * 0
            L_out += w_frac * max(Frac(0,1), U3[j])
    return (L, U, L_out, U_out)

L_A, U_A, L_A_out, U_A_out = interval_forward([A_W1_i, A_W2_i, A_W3_i, A_W4_i], [A_b1_i, A_b2_i, A_b3_i, A_b4_i])
L_B, U_B, L_B_out, U_B_out = interval_forward([B_W1_i, B_W2_i, B_W3_i, B_W4_i], [B_b1_i, B_b2_i, B_b3_i, B_b4_i])

print("Bounds computed.")
print(f"A output range: [{float(L_A_out)}, {float(U_A_out)}]")
print(f"B output range: [{float(L_B_out)}, {float(U_B_out)}]")

# Now set up MILP using pulp (hopefully available)
try:
    import pulp
except ImportError:
    print("pulp not available, trying ortools...")
    try:
        from ortools.sat.python import cp_model
    except ImportError:
        print("No MILP solver available.")
        # fallback: use scipy optimize? Maybe not.
        raise

# Since we don't know which solver is available, let's first try to import pulp.
# Actually, in the sandbox, the solver might be `mip` (python-mip) or `pulp`. Let's try to import pulp.
import sys
if 'pulp' not in sys.modules:
    try:
        import pulp
        print("pulp imported")
    except:
        try:
            from ortools.sat.python import cp_model
            print("ortools cp_model imported")
        except:
            print("No MILP solver found")
