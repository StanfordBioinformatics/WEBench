# WHY: Use gradient ascent on the difference to find a point with larger difference.
import numpy as np

A_W1 = W['A_W1']; A_b1 = W['A_b1']; A_W2 = W['A_W2']; A_b2 = W['A_b2']
A_W3 = W['A_W3']; A_b3 = W['A_b3']; A_W4 = W['A_W4']; A_b4 = W['A_b4']
B_W1 = W['B_W1']; B_b1 = W['B_b1']; B_W2 = W['B_W2']; B_b2 = W['B_b2']
B_W3 = W['B_W3']; B_b3 = W['B_b3']; B_W4 = W['B_W4']; B_b4 = W['B_b4']

def forward_with_grad(W1,b1,W2,b2,W3,b3,W4,b4,x):
    # returns y, gradient
    # layer 1
    z1 = x @ W1.T + b1
    h1 = np.maximum(0, z1)
    J1 = (z1 > 0).astype(float)  # diagonal of Jacobian
    # layer 2
    z2 = h1 @ W2.T + b2
    h2 = np.maximum(0, z2)
    J2 = (z2 > 0).astype(float)
    # layer 3
    z3 = h2 @ W3.T + b3
    h3 = np.maximum(0, z3)
    J3 = (z3 > 0).astype(float)
    y = h3 @ W4.T + b4
    # gradient: backprop
    dy = W4.T  # (256,1)
    # layer 3
    dh3 = dy * J3.reshape(-1,1)  # elementwise? Actually dy is (256,1), J3 is (256,), we want diag(J3) @ dy
    # more simply: gradient of y w.r.t x = W4 @ diag(J3) @ W3 @ diag(J2) @ W2 @ diag(J1) @ W1
    # Let's compute step by step
    # g = W4 * (J3 * (W3 @ (J2 * (W2 @ (J1 * W1)))? No, need to handle shapes.
    # We can use chain rule:
    # dy/dh3 = W4  (shape (1,256))
    # dh3/dz3 = diag(J3) (256,256)
    # dz3/dh2 = W3 (256,256)
    # ...
    # dy/dx = W4 @ diag(J3) @ W3 @ diag(J2) @ W2 @ diag(J1) @ W1
    # Since W4 is (1,256), result is (1,16)
    grad = W4 @ np.diag(J3) @ W3 @ np.diag(J2) @ W2 @ np.diag(J1) @ W1
    return y[0], grad[0]

def diff_and_grad(x):
    yA, gA = forward_with_grad(A_W1,A_b1,A_W2,A_b2,A_W3,A_b3,A_W4,A_b4,x)
    yB, gB = forward_with_grad(B_W1,B_b1,B_W2,B_b2,B_W3,B_b3,B_W4,B_b4,x)
    d = yA - yB
    g = gA - gB
    return d, g

# Gradient ascent
np.random.seed(0)
best_diff = 0
best_x = None
for _ in range(100):
    x = np.random.uniform(-1, 1, 16)
    for step in range(50):
        d, g = diff_and_grad(x)
        if abs(d) > best_diff:
            best_diff = abs(d)
            best_x = x.copy()
            # print(f"New best diff: {best_diff:.6f}")
        if np.linalg.norm(g) < 1e-15:
            break
        # line search in gradient direction
        # Move in direction that increases d (if d>0) or decreases (if d<0)
        direction = g if d >= 0 else -g
        # clip to box
        # find max step size such that x + t*direction stays in [-1,1]
        alpha = 1.0
        for i in range(16):
            if direction[i] > 0:
                alpha = min(alpha, (1 - x[i]) / direction[i])
            elif direction[i] < 0:
                alpha = min(alpha, (-1 - x[i]) / direction[i])
        if alpha < 1e-12:
            break
        # backtracking line search
        while alpha > 1e-12:
            x_new = x + alpha * direction
            d_new, _ = diff_and_grad(x_new)
            if abs(d_new) > abs(d) + 1e-12:
                x = x_new
                break
            alpha *= 0.5
        else:
            break

print("Best diff found:", best_diff)
if best_diff > 1:
    print("Counterexample found!")
    print("x:", best_x)
else:
    print("No large diff found.")
