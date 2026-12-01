# WHY: Implement LP-based search for a counterexample by fixing activation patterns.
import numpy as np
from scipy.optimize import linprog
import time

A_W1 = W['A_W1']; A_b1 = W['A_b1']; A_W2 = W['A_W2']; A_b2 = W['A_b2']; A_W3 = W['A_W3']; A_b3 = W['A_b3']; A_W4 = W['A_W4']; A_b4 = W['A_b4']
B_W1 = W['B_W1']; B_b1 = W['B_b1']; B_W2 = W['B_W2']; B_b2 = W['B_b2']; B_W3 = W['B_W3']; B_b3 = W['B_b3']; B_W4 = W['B_W4']; B_b4 = W['B_b4']

def get_pattern_and_linear(x):
    # Compute both networks and return the pattern (active/inactive) and the linear functions.
    # x shape (16,)
    z1_A = x @ A_W1.T + A_b1
    h1_A = np.maximum(0, z1_A)
    active1_A = (z1_A > 0).astype(float)
    z2_A = h1_A @ A_W2.T + A_b2
    h2_A = np.maximum(0, z2_A)
    active2_A = (z2_A > 0).astype(float)
    z3_A = h2_A @ A_W3.T + A_b3
    h3_A = np.maximum(0, z3_A)
    active3_A = (z3_A > 0).astype(float)
    y_A = h3_A @ A_W4.T + A_b4
    
    z1_B = x @ B_W1.T + B_b1
    h1_B = np.maximum(0, z1_B)
    active1_B = (z1_B > 0).astype(float)
    z2_B = h1_B @ B_W2.T + B_b2
    h2_B = np.maximum(0, z2_B)
    active2_B = (z2_B > 0).astype(float)
    z3_B = h2_B @ B_W3.T + B_b3
    h3_B = np.maximum(0, z3_B)
    active3_B = (z3_B > 0).astype(float)
    y_B = h3_B @ B_W4.T + B_b4
    
    pattern = {
        'A1': active1_A, 'A2': active2_A, 'A3': active3_A,
        'B1': active1_B, 'B2': active2_B, 'B3': active3_B,
    }
    return pattern, y_A, y_B

def build_lp_for_pattern(pattern):
    # Build matrices for the LP: maximize y_A - y_B subject to pattern constraints and x in [-1,1].
    # Variables: x (16)
    # We'll construct the linear coefficients for y_A and y_B in terms of x.
    # For each network, the output is linear in x under the pattern.
    # We can compute the linear mapping from x to output by backprop with the pattern.
    # Actually, we can compute the linear coefficients directly: 
    # y = W4 * D3 * W3 * D2 * W2 * D1 * W1 * x + constant,
    # where D_l are diagonal matrices with active indicators.
    # Also add biases with the same masking.
    
    # For network A:
    D1_A = np.diag(pattern['A1'])
    D2_A = np.diag(pattern['A2'])
    D3_A = np.diag(pattern['A3'])
    # Output linear coefficients:
    C_A = A_W4 @ D3_A @ A_W3 @ D2_A @ A_W2 @ D1_A @ A_W1  # shape (1, 16)
    # Constant:
    const_A = A_b4[0] + A_W4 @ D3_A @ (A_b3 + A_W3 @ D2_A @ (A_b2 + A_W2 @ D1_A @ A_b1))
    # Wait: careful with biases: 
    # z1 = W1 x + b1, h1 = D1 z1 = D1 W1 x + D1 b1
    # z2 = W2 h1 + b2 = W2 D1 W1 x + W2 D1 b1 + b2, h2 = D2 z2 = D2 W2 D1 W1 x + D2 W2 D1 b1 + D2 b2
    # z3 = W3 h2 + b3 = W3 D2 W2 D1 W1 x + W3 D2 W2 D1 b1 + W3 D2 b2 + b3, h3 = D3 z3
    # y = W4 h3 + b4 = W4 D3 W3 D2 W2 D1 W1 x + W4 D3 (W3 D2 (W2 D1 b1 + b2) + b3) + b4
    # So constant = b4 + W4 D3 b3 + W4 D3 W3 D2 b2 + W4 D3 W3 D2 W2 D1 b1
    
    const_A = A_b4[0]
    const_A += A_W4 @ (D3_A @ A_b3)
    const_A += A_W4 @ D3_A @ A_W3 @ D2_A @ A_b2
    const_A += A_W4 @ D3_A @ A_W3 @ D2_A @ A_W2 @ D1_A @ A_b1
    
    # Similarly for B:
    D1_B = np.diag(pattern['B1'])
    D2_B = np.diag(pattern['B2'])
    D3_B = np.diag(pattern['B3'])
    C_B = B_W4 @ D3_B @ B_W3 @ D2_B @ B_W2 @ D1_B @ B_W1
    const_B = B_b4[0] + B_W4 @ D3_B @ B_b3 + B_W4 @ D3_B @ B_W3 @ D2_B @ B_b2 + B_W4 @ D3_B @ B_W3 @ D2_B @ B_W2 @ D1_B @ B_b1
    
    C_diff = (C_A - C_B).ravel()  # shape (16,)
    const_diff = const_A - const_B  # scalar
    
    # Now build constraints for the pattern:
    # For each unit, if active, require preact >= 0; if inactive, preact <= 0.
    # The preact expressions are linear in x.
    # We'll build them for each layer.
    # Variables: x (16). We'll add constraints: A_ub x <= b_ub, A_eq x = b_eq (none).
    
    A_ub = []  # rows of constraints
    b_ub = []
    
    # Layer 1 A:
    # z1 = W1 x + b1. For active j: z1_j >= 0 => -W1_j x <= b1_j
    # For inactive j: z1_j <= 0 => W1_j x <= -b1_j
    for j in range(256):
        if pattern['A1'][j]:
            A_ub.append(-A_W1[j])  # -W1_j x <= b1_j
            b_ub.append(A_b1[j])
        else:
            A_ub.append(A_W1[j])   # W1_j x <= -b1_j
            b_ub.append(-A_b1[j])
    # Layer 2 A:
    # z2 = W2 h1 + b2. h1 = D1 (W1 x + b1). So z2 = W2 D1 W1 x + W2 D1 b1 + b2.
    W2D1W1 = A_W2 @ D1_A @ A_W1  # (256, 16)
    b2_eff = A_b2 + A_W2 @ D1_A @ A_b1  # (256,)
    for j in range(256):
        if pattern['A2'][j]:
            A_ub.append(-W2D1W1[j])
            b_ub.append(b2_eff[j])
        else:
            A_ub.append(W2D1W1[j])
            b_ub.append(-b2_eff[j])
    # Layer 3 A:
    W3D2W2D1W1 = A_W3 @ D2_A @ A_W2 @ D1_A @ A_W1
    b3_eff = A_b3 + A_W3 @ D2_A @ (A_b2 + A_W2 @ D1_A @ A_b1)
    for j in range(256):
        if pattern['A3'][j]:
            A_ub.append(-W3D2W2D1W1[j])
            b_ub.append(b3_eff[j])
        else:
            A_ub.append(W3D2W2D1W1[j])
            b_ub.append(-b3_eff[j])
    
    # Layer 1 B:
    for j in range(256):
        if pattern['B1'][j]:
            A_ub.append(-B_W1[j])
            b_ub.append(B_b1[j])
        else:
            A_ub.append(B_W1[j])
            b_ub.append(-B_b1[j])
    # Layer 2 B:
    W2D1W1_B = B_W2 @ D1_B @ B_W1
    b2_eff_B = B_b2 + B_W2 @ D1_B @ B_b1
    for j in range(256):
        if pattern['B2'][j]:
            A_ub.append(-W2D1W1_B[j])
            b_ub.append(b2_eff_B[j])
        else:
            A_ub.append(W2D1W1_B[j])
            b_ub.append(-b2_eff_B[j])
    # Layer 3 B:
    W3D2W2D1W1_B = B_W3 @ D2_B @ B_W2 @ D1_B @ B_W1
    b3_eff_B = B_b3 + B_W3 @ D2_B @ (B_b2 + B_W2 @ D1_B @ B_b1)
    for j in range(256):
        if pattern['B3'][j]:
            A_ub.append(-W3D2W2D1W1_B[j])
            b_ub.append(b3_eff_B[j])
        else:
            A_ub.append(W3D2W2D1W1_B[j])
            b_ub.append(-b3_eff_B[j])
    
    A_ub = np.array(A_ub)
    b_ub = np.array(b_ub)
    
    # Bounds for x: -1 <= x <= 1
    bounds = [(-1, 1) for _ in range(16)]
    
    return C_diff, const_diff, A_ub, b_ub, bounds

# Test on a random point
rng = np.random.default_rng(42)
x0 = rng.uniform(-1, 1, 16)
pattern, yA, yB = get_pattern_and_linear(x0)
print(f"Initial point: yA={yA}, yB={yB}, diff={yA-yB}")
C_diff, const_diff, A_ub, b_ub, bounds = build_lp_for_pattern(pattern)
print(f"Linear diff: const={const_diff}, max coeff={np.max(np.abs(C_diff))}")

# Solve LP to maximize diff (minimize -diff)
res = linprog(-C_diff, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method='highs')
print("LP status:", res.success, "message:", res.message)
if res.success:
    x_opt = res.x
    diff_opt = -res.fun + const_diff
    print(f"LP optimal x: {x_opt}")
    print(f"LP optimal diff: {diff_opt}")
    # Evaluate actual diff at x_opt
    _, yA_opt, yB_opt = get_pattern_and_linear(x_opt)
    print(f"Actual diff at x_opt: {yA_opt - yB_opt}")
