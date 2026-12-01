# WHY: Implement a local search for a counterexample by solving LP in each linear region.
import numpy as np
from scipy.optimize import linprog
import time, itertools

A_W1 = W['A_W1']; A_b1 = W['A_b1']; A_W2 = W['A_W2']; A_b2 = W['A_b2']; A_W3 = W['A_W3']; A_b3 = W['A_b3']; A_W4 = W['A_W4']; A_b4 = W['A_b4']
B_W1 = W['B_W1']; B_b1 = W['B_b1']; B_W2 = W['B_W2']; B_b2 = W['B_b2']; B_W3 = W['B_W3']; B_b3 = W['B_b3']; B_W4 = W['B_W4']; B_b4 = W['B_b4']

def forward_all(x):
    # returns yA, yB, and patterns for both networks
    z1A = x @ A_W1.T + A_b1; h1A = np.maximum(0, z1A); act1A = (z1A > 0)
    z2A = h1A @ A_W2.T + A_b2; h2A = np.maximum(0, z2A); act2A = (z2A > 0)
    z3A = h2A @ A_W3.T + A_b3; h3A = np.maximum(0, z3A); act3A = (z3A > 0)
    yA = h3A @ A_W4.T + A_b4

    z1B = x @ B_W1.T + B_b1; h1B = np.maximum(0, z1B); act1B = (z1B > 0)
    z2B = h1B @ B_W2.T + B_b2; h2B = np.maximum(0, z2B); act2B = (z2B > 0)
    z3B = h2B @ B_W3.T + B_b3; h3B = np.maximum(0, z3B); act3B = (z3B > 0)
    yB = h3B @ B_W4.T + B_b4

    return yA, yB, (act1A, act2A, act3A), (act1B, act2B, act3B)

def solve_lp_for_region(actA, actB, objective='diff'):
    # actA: tuple of 3 boolean arrays for layers 1,2,3 of A (256 each)
    # actB: same for B
    # We'll build an LP with variables: x (16)
    # The output yA and yB are linear functions of x under the fixed ReLU pattern.
    # We need to compute the linear coefficients for yA and yB given the patterns.
    # We also need constraints: for each unit, if active, preact >= 0; if inactive, preact <= 0.
    # These are linear constraints in x.

    n_vars = 16
    # Build linear expressions for yA and yB
    # yA = C_A @ x + d_A
    # We can compute C_A by backprop through the active units.
    D1A = np.diag(actA[0].astype(float))
    D2A = np.diag(actA[1].astype(float))
    D3A = np.diag(actA[2].astype(float))
    C_A = (A_W4 @ D3A @ A_W3 @ D2A @ A_W2 @ D1A @ A_W1).ravel()
    d_A = A_b4[0] + A_W4 @ D3A @ (A_b3 + A_W3 @ D2A @ (A_b2 + A_W2 @ D1A @ A_b1))
    D1B = np.diag(actB[0].astype(float))
    D2B = np.diag(actB[1].astype(float))
    D3B = np.diag(actB[2].astype(float))
    C_B = (B_W4 @ D3B @ B_W3 @ D2B @ B_W2 @ D1B @ B_W1).ravel()
    d_B = B_b4[0] + B_W4 @ D3B @ (B_b3 + B_W3 @ D2B @ (B_b2 + B_W2 @ D1B @ B_b1))

    C_diff = C_A - C_B
    d_diff = d_A - d_B

    # Constraints for pattern
    # For each unit, preact >= 0 if active, <= 0 if inactive.
    A_ub = []
    b_ub = []
    # A layer 1
    for j in range(256):
        if actA[0][j]:
            # -W1[j] @ x <= b1[j]
            A_ub.append(-A_W1[j])
            b_ub.append(A_b1[j])
        else:
            A_ub.append(A_W1[j])
            b_ub.append(-A_b1[j])
    # A layer 2: preact = W2 h1 + b2 = W2 D1 (W1 x + b1) + b2
    W2D1W1 = A_W2 @ D1A @ A_W1
    W2D1b1_b2 = A_b2 + A_W2 @ D1A @ A_b1
    for j in range(256):
        if actA[1][j]:
            A_ub.append(-W2D1W1[j])
            b_ub.append(W2D1b1_b2[j])
        else:
            A_ub.append(W2D1W1[j])
            b_ub.append(-W2D1b1_b2[j])
    # A layer 3
    W3D2W2D1W1 = A_W3 @ D2A @ A_W2 @ D1A @ A_W1
    W3D2W2D1b1_b3 = A_b3 + A_W3 @ D2A @ (A_b2 + A_W2 @ D1A @ A_b1)
    for j in range(256):
        if actA[2][j]:
            A_ub.append(-W3D2W2D1W1[j])
            b_ub.append(W3D2W2D1b1_b3[j])
        else:
            A_ub.append(W3D2W2D1W1[j])
            b_ub.append(-W3D2W2D1b1_b3[j])

    # B layer 1
    for j in range(256):
        if actB[0][j]:
            A_ub.append(-B_W1[j])
            b_ub.append(B_b1[j])
        else:
            A_ub.append(B_W1[j])
            b_ub.append(-B_b1[j])
    # B layer 2
    W2D1W1_B = B_W2 @ D1B @ B_W1
    W2D1b1_b2_B = B_b2 + B_W2 @ D1B @ B_b1
    for j in range(256):
        if actB[1][j]:
            A_ub.append(-W2D1W1_B[j])
            b_ub.append(W2D1b1_b2_B[j])
        else:
            A_ub.append(W2D1W1_B[j])
            b_ub.append(-W2D1W1b1_b2_B[j])
    # B layer 3
    W3D2W2D1W1_B = B_W3 @ D2B @ B_W2 @ D1B @ B_W1
    W3D2W2D1b1_b3_B = B_b3 + B_W3 @ D2B @ (B_b2 + B_W2 @ D1B @ B_b1)
    for j in range(256):
        if actB[2][j]:
            A_ub.append(-W3D2W2D1W1_B[j])
            b_ub.append(W3D2W2D1b1_b3_B[j])
        else:
            A_ub.append(W3D2W2D1W1_B[j])
            b_ub.append(-W3D2W2D1b1_b3_B[j])

    A_ub = np.array(A_ub)
    b_ub = np.array(b_ub)
    bounds = [(-1, 1) for _ in range(16)]

    if objective == 'diff':
        c = -C_diff  # minimize -diff => maximize diff
        res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method='highs')
        if res.success:
            x_opt = res.x
            diff_opt = -res.fun + d_diff
            return x_opt, diff_opt
        else:
            return None, None
    elif objective == 'abs_diff':
        # Maximize |diff| is non-linear. We can try maximizing diff and -diff separately.
        # We'll just do diff.
        pass

# Start from many random points, solve LP in that region, and check if diff > 1.
rng = np.random.default_rng(42)
best_diff = -1
best_x = None
start_time = time.time()
for trial in range(200):
    x0 = rng.uniform(-1, 1, 16)
    yA, yB, actA, actB = forward_all(x0)
    x_opt, diff_opt = solve_lp_for_region(actA, actB)
    if x_opt is not None:
        # evaluate true networks at x_opt to verify diff
        yA_true, yB_true, _, _ = forward_all(x_opt)
        diff_true = yA_true - yB_true
        if abs(diff_true) > best_diff:
            best_diff = abs(diff_true)
            best_x = x_opt
            print(f"Trial {trial}: diff_true={diff_true}, best so far: {best_diff}")
            if best_diff > 1:
                print("Found counterexample!")
                break
    if time.time() - start_time > 600:
        break

print(f"Best diff found: {best_diff}")
if best_x is not None:
    print(f"Best x: {best_x}")
