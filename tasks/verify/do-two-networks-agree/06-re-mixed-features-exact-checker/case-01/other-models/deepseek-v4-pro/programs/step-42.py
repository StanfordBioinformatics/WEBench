# WHY: Use gradient ascent to search for a point where |y_A - y_B| is large.
import numpy as np

A_W1 = W['A_W1']; A_b1 = W['A_b1']; A_W2 = W['A_W2']; A_b2 = W['A_b2']; A_W3 = W['A_W3']; A_b3 = W['A_b3']; A_W4 = W['A_W4']; A_b4 = W['A_b4']
B_W1 = W['B_W1']; B_b1 = W['B_b1']; B_W2 = W['B_W2']; B_b2 = W['B_b2']; B_W3 = W['B_W3']; B_b3 = W['B_b3']; B_W4 = W['B_W4']; B_b4 = W['B_b4']

def forward_and_grad(W1, b1, W2, b2, W3, b3, W4, b4, x):
    # x shape (16,)
    # Returns y, gradient of y wrt x
    z1 = x @ W1.T + b1  # (256,)
    h1 = np.maximum(0, z1)
    dz1 = (z1 > 0).astype(float)  # derivative of ReLU
    z2 = h1 @ W2.T + b2  # (256,)
    h2 = np.maximum(0, z2)
    dz2 = (z2 > 0).astype(float)
    z3 = h2 @ W3.T + b3  # (256,)
    h3 = np.maximum(0, z3)
    dz3 = (z3 > 0).astype(float)
    y = h3 @ W4.T + b4  # (1,)
    # Backprop
    dy_dh3 = W4  # (1, 256)
    dy_dz3 = dy_dh3 * dz3  # (1, 256)
    dy_dh2 = dy_dz3 @ W3  # (1, 256)
    dy_dz2 = dy_dh2 * dz2
    dy_dh1 = dy_dz2 @ W2  # (1, 256)
    dy_dz1 = dy_dh1 * dz1
    dy_dx = dy_dz1 @ W1  # (1, 16)
    return y, dy_dx.ravel()

def maximize_diff(seed, steps=1000, lr=0.1):
    x = seed.copy()
    best_diff = -1
    best_x = x
    for i in range(steps):
        yA, gA = forward_and_grad(A_W1, A_b1, A_W2, A_b2, A_W3, A_b3, A_W4, A_b4, x)
        yB, gB = forward_and_grad(B_W1, B_b1, B_W2, B_b2, B_W3, B_b3, B_W4, B_b4, x)
        diff = yA - yB
        grad = gA - gB
        # gradient ascent on diff^2? or just diff? We'll do ascent on diff directly.
        # If diff is negative, we want to go in direction of grad; if positive, also grad.
        # Actually, we want to maximize |diff|. We'll do ascent on diff (if diff>0) or descent (if diff<0).
        # We'll use sign of diff to determine direction.
        direction = np.sign(diff) * grad
        # Also project to box after update
        x_new = x + lr * direction
        # clip to [-1, 1]
        x_new = np.clip(x_new, -1, 1)
        # Evaluate new diff
        yA_new, _ = forward_and_grad(A_W1, A_b1, A_W2, A_b2, A_W3, A_b3, A_W4, A_b4, x_new)
        yB_new, _ = forward_and_grad(B_W1, B_b1, B_W2, B_b2, B_W3, B_b3, B_W4, B_b4, x_new)
        diff_new = yA_new - yB_new
        if np.abs(diff_new) > best_diff:
            best_diff = np.abs(diff_new)
            best_x = x_new
        # If diff_new is not improving, maybe reduce lr or stop
        x = x_new
        # lr decay
        lr *= 0.999
    return best_x, best_diff

# Start from many random points
rng = np.random.default_rng(12345)
best_overall = -1
best_x_overall = None
for trial in range(200):
    seed = rng.uniform(-1, 1, 16)
    x_opt, diff_opt = maximize_diff(seed, steps=200, lr=0.05)
    if diff_opt > best_overall:
        best_overall = diff_opt
        best_x_overall = x_opt
        print(f"Trial {trial}: new best diff {best_overall} at {x_opt}")
print("Final best diff:", best_overall)
print("Best x:", best_x_overall)
