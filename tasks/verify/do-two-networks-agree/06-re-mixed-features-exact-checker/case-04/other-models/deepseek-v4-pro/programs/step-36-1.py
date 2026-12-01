# WHY: Use LP to maximize y_A - y_B assuming all ReLUs are active. If the optimal value > 1 and satisfies the constraints, we have a counterexample.
import numpy as np
from scipy.optimize import linprog
import time

# Load arrays
arrays = {k: W[k] for k in W.keys()}

A_W1 = arrays['A_W1']  # (256,16)
A_b1 = arrays['A_b1']
A_W2 = arrays['A_W2']
A_b2 = arrays['A_b2']
A_W3 = arrays['A_W3']
A_b3 = arrays['A_b3']
A_W4 = arrays['A_W4']  # (1,256)
A_b4 = arrays['A_b4']

B_W1 = arrays['B_W1']
B_b1 = arrays['B_b1']
B_W2 = arrays['B_W2']
B_b2 = arrays['B_b2']
B_W3 = arrays['B_W3']
B_b3 = arrays['B_b3']
B_W4 = arrays['B_W4']
B_b4 = arrays['B_b4']

# Compose all-active affine functions
def compose(W1,b1,W2,b2,W3,b3,W4,b4):
    C1 = W1  # (256,16)
    d1 = b1
    C2 = W2 @ C1
    d2 = W2 @ d1 + b2
    C3 = W3 @ C2
    d3 = W3 @ d2 + b3
    C_out = W4 @ C3
    d_out = W4 @ d3 + b4
    return (C1,d1), (C2,d2), (C3,d3), (C_out, d_out)

(AC1, Ad1), (AC2, Ad2), (AC3, Ad3), (AC_out, Ad_out) = compose(A_W1,A_b1,A_W2,A_b2,A_W3,A_b3,A_W4,A_b4)
(BC1, Bd1), (BC2, Bd2), (BC3, Bd3), (BC_out, Bd_out) = compose(B_W1,B_b1,B_W2,B_b2,B_W3,B_b3,B_W4,B_b4)

# Difference affine function
diff_C = (AC_out - BC_out).flatten()  # (16,)
diff_d = (Ad_out - Bd_out).flatten()[0]

# Constraints: for each neuron in A and B, pre-activation >= 0.
# A layer 1: AC1 x + Ad1 >= 0
# A layer 2: AC2 x + Ad2 >= 0
# A layer 3: AC3 x + Ad3 >= 0
# B layer 1: BC1 x + Bd1 >= 0
# B layer 2: BC2 x + Bd2 >= 0
# B layer 3: BC3 x + Bd3 >= 0

# We'll stack all constraints into A_ub x <= b_ub? linprog uses A_ub x <= b_ub for inequality. 
# We need A x >= b, so -A x <= -b.
A_ub = []
b_ub = []
for C, d in [(AC1, Ad1), (AC2, Ad2), (AC3, Ad3), (BC1, Bd1), (BC2, Bd2), (BC3, Bd3)]:
    # C x + d >= 0  =>  -C x <= d
    A_ub.append(-C)
    b_ub.append(d)

A_ub = np.concatenate(A_ub, axis=0)
b_ub = np.concatenate(b_ub, axis=0)

# Bounds for x: -1 <= x_i <= 1
bounds = [(-1, 1)] * 16

# Objective: maximize diff_C x + diff_d => minimize -diff_C x
c = -diff_C  # linprog minimizes

# Solve LP
print("Solving LP for max difference (all active)...")
t0 = time.time()
res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method='highs')
print(f"LP solved in {time.time()-t0:.2f}s")
print("Success:", res.success)
print("Optimal value (max diff):", -res.fun + diff_d)  # careful: res.fun is c^T x, so -res.fun is diff_C x, plus diff_d

if res.success:
    x_opt = res.x
    diff_val = -res.fun + diff_d
    print("Candidate x:", x_opt)
    print("Max diff under all-active:", diff_val)
    # Check if constraints satisfied (should be)
    violations = 0
    for C, d in [(AC1, Ad1), (AC2, Ad2), (AC3, Ad3), (BC1, Bd1), (BC2, Bd2), (BC3, Bd3)]:
        vals = C @ x_opt + d
        if np.any(vals < -1e-10):
            violations += np.sum(vals < -1e-10)
    print("Constraint violations:", violations)
    if diff_val > 1:
        print("Found potential counterexample with diff > 1")
        # Save for EXECUTE
        np.save('/work/candidate_x.npy', x_opt)
    else:
        print("Max diff <= 1 under all-active pattern.")
else:
    print("LP failed.")
