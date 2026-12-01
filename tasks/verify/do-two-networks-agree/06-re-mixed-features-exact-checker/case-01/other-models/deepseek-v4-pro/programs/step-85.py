# WHY: Implement robust LP search for counterexample in each linear region.
import numpy as np
from scipy.optimize import linprog
import time

A_W1 = W['A_W1']; A_b1 = W['A_b1']; A_W2 = W['A_W2']; A_b2 = W['A_b2']; A_W3 = W['A_W3']; A_b3 = W['A_b3']; A_W4 = W['A_W4']; A_b4 = W['A_b4']
B_W1 = W['B_W1']; B_b1 = W['B_b1']; B_W2 = W['B_W2']; B_b2 = W['B_b2']; B_W3 = W['B_W3']; B_b3 = W['B_b3']; B_W4 = W['B_W4']; B_b4 = W['B_b4']

def get_patterns(x):
    z1A = x @ A_W1.T + A_b1; act1A = z1A > 0
    h1A = np.maximum(0, z1A)
    z2A = h1A @ A_W2.T + A_b2; act2A = z2A > 0
    h2A = np.maximum(0, z2A)
    z3A = h2A @ A_W3.T + A_b3; act3A = z3A > 0

    z1B = x @ B_W1.T + B_b1; act1B = z1B > 0
    h1B = np.maximum(0, z1B)
    z2B = h1B @ B_W2.T + B_b2; act2B = z2B > 0
    h2B = np.maximum(0, z2B)
    z3B = h2B @ B_W3.T + B_b3; act3B = z3B > 0
    return (act1A, act2A, act3A), (act1B, act2B, act3B)

def solve_lp_region(actA, actB):
    # Returns x_opt, max_diff, min_diff (max of diff, min of diff) in that region.
    # If infeasible, return None.
    n_vars = 16
    D1A = np.diag(actA[0].astype(float))
    D2A = np.diag(actA[1].astype(float))
    D3A = np.diag(actA[2].astype(float))
    D1B = np.diag(actB[0].astype(float))
    D2B = np.diag(actB[1].astype(float))
    D3B = np.diag(actB[2].astype(float))

    # Output linear coefficients
    C_A = (A_W4 @ D3A @ A_W3 @ D2A @ A_W2 @ D1A @ A_W1).ravel()
    d_A = A_b4[0] + A_W4 @ D3A @ (A_b3 + A_W3 @ D2A @ (A_b2 + A_W2 @ D1A @ A_b1))
    C_B = (B_W4 @ D3B @ B_W3 @ D2B @ B_W2 @ D1B @ B_W1).ravel()
    d_B = B_b4[0] + B_W4 @ D3B @ (B_b3 + B_W3 @ D2B @ (B_b2 + B_W2 @ D1B @ B_b1))
    C_diff = C_A - C_B
    d_diff = d_A - d_B

    # Constraints for pattern
    A_ub = []
    b_ub = []
    # A layer 1
    for j in range(256):
        if actA[0][j]:
            A_ub.append(-A_W1[j])
            b_ub.append(A_b1[j])
        else:
            A_ub.append(A_W1[j])
            b_ub.append(-A_b1[j])
    # A layer 2
    W2D1W1 = A_W2 @ D1A @ A_W1
    b2_eff = A_b2 + A_W2 @ D1A @ A_b1
    for j in range(256):
        if actA[1][j]:
            A_ub.append(-W2D1W1[j])
            b_ub.append(b2_eff[j])
        else:
            A_ub.append(W2D1W1[j])
            b_ub.append(-b2_eff[j])
    # A layer 3
    W3D2W2D1W1 = A_W3 @ D2A @ A_W2 @ D1A @ A_W1
    b3_eff = A_b3 + A_W3 @ D2A @ (A_b2 + A_W2 @ D1A @ A_b1)
    for j in range(256):
        if actA[2][j]:
            A_ub.append(-W3D2W2D1W1[j])
            b_ub.append(b3_eff[j])
        else:
            A_ub.append(W3D2W2D1W1[j])
            b_ub.append(-b3_eff[j])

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
    b2_eff_B = B_b2 + B_W2 @ D1B @ B_b1
    for j in range(256):
        if actB[1][j]:
            A_ub.append(-W2D1W1_B[j])
            b_ub.append(b2_eff_B[j])
        else:
            A_ub.append(W2D1W1_B[j])
            b_ub.append(-b2_eff_B[j])
    # B layer 3
    W3D2W2D1W1_B = B_W3 @ D2B @ B_W2 @ D1B @ B_W1
    b3_eff_B = B_b3 + B_W3 @ D2B @ (B_b2 + B_W2 @ D1B @ B_b1)
    for j in range(256):
        if actB[2][j]:
            A_ub.append(-W3D2W2D1W1_B[j])
            b_ub.append(b3_eff_B[j])
        else:
            A_ub.append(W3D2W2D1W1_B[j])
            b_ub.append(-b3_eff_B[j])

    A_ub = np.array(A_ub)
    b_ub = np.array(b_ub)
    bounds = [(-1, 1) for _ in range(16)]

    # Maximize diff
    c = -C_diff
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method='highs')
    if res.success:
        x_max = res.x
        diff_max = -res.fun + d_diff
    else:
        return None, None, None

    # Minimize diff (maximize -diff)
    c = C_diff
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method='highs')
    if res.success:
        x_min = res.x
        diff_min = res.fun + d_diff
    else:
        return None, None, None

    # Return the point with larger absolute diff
    if abs(diff_max) >= abs(diff_min):
        return x_max, diff_max, 'max'
    else:
        return x_min, diff_min, 'min'

# Search from random starts
rng = np.random.default_rng(7777)
best_diff = -1.0
best_x = None
start = time.time()
for trial in range(500):
    x0 = rng.uniform(-1, 1, 16)
    actA, actB = get_patterns(x0)
    x_opt, diff_opt, _ = solve_lp_region(actA, actB)
    if x_opt is not None:
        # Evaluate actual diff (should match LP diff if pattern is correct at x_opt, but due to floating point, pattern might change)
        actA2, actB2 = get_patterns(x_opt)
        if all(np.array_equal(actA[i], actA2[i]) for i in range(3)) and all(np.array_equal(actB[i], actB2[i]) for i in range(3)):
            # pattern consistent
            actual_diff = diff_opt  # LP diff is exact for that linear region
        else:
            # pattern changed; compute actual diff via forward
            yA = ((np.maximum(0, np.maximum(0, np.maximum(0, x_opt @ A_W1.T + A_b1) @ A_W2.T + A_b2) @ A_W3.T + A_b3) @ A_W4.T + A_b4)[0]
            yB = ((np.maximum(0, np.maximum(0, np.maximum(0, x_opt @ B_W1.T + B_b1) @ B_W2.T + B_b2) @ B_W3.T + B_b3) @ B_W4.T + B_b4)[0]
            actual_diff = yA - yB
        if abs(actual_diff) > best_diff:
            best_diff = abs(actual_diff)
            best_x = x_opt
            print(f"Trial {trial}: diff={actual_diff}, best={best_diff}")
            if best_diff > 1:
                print("Found counterexample!")
                break
    if time.time() - start > 120:
        print("Time limit reached.")
        break

print(f"Best diff: {best_diff}")
if best_x is not None:
    print(f"Best x: {best_x}")
    # Save for submission
    np.savez('/work/answer.npz', verdict=np.array([0.0]), x=best_x,
             a_kind=np.zeros((3,256)), a_group=np.zeros((3,256)), a_scale=np.ones((3,256)),
             b_kind=np.zeros((3,256)), b_group=np.zeros((3,256)), b_scale=np.ones((3,256)))
