# WHY: Use gradient ascent to maximize A0 pre-activation (z3_0) to see if it can be >0.
import numpy as np
import torch  # not available, use numpy

A_W1 = W['A_W1']; A_b1 = W['A_b1']; A_W2 = W['A_W2']; A_b2 = W['A_b2']; A_W3 = W['A_W3']; A_b3 = W['A_b3']

def forward_z3_0(x):
    z1 = x @ A_W1.T + A_b1
    h1 = np.maximum(0, z1)
    z2 = h1 @ A_W2.T + A_b2
    h2 = np.maximum(0, z2)
    z3 = h2 @ A_W3.T + A_b3
    return z3[0]

def grad_z3_0(x):
    z1 = x @ A_W1.T + A_b1
    h1 = np.maximum(0, z1)
    dz1 = (z1 > 0).astype(float)
    z2 = h1 @ A_W2.T + A_b2
    h2 = np.maximum(0, z2)
    dz2 = (z2 > 0).astype(float)
    z3 = h2 @ A_W3.T + A_b3
    dz3 = (z3 > 0).astype(float)  # but we want gradient of z3[0], not ReLU
    # Gradient of z3[0] w.r.t x
    # z3_0 = sum_j W3[0,j] h2_j + b3_0
    # d z3_0 / d x = W3[0,:] @ (dz2 * (W2 @ (dz1 * W1)))
    # Actually, d h2_j / d x = dz2_j * (d z2_j / d x)
    # d z2_j / d x = sum_k W2[j,k] * d h1_k / d x = sum_k W2[j,k] * dz1_k * W1[k,:]
    # So d z3_0 / d x = sum_j W3[0,j] * dz2_j * (sum_k W2[j,k] * dz1_k * W1[k,:])
    # = W1.T @ (dz1 * (W2.T @ (dz2 * W3[0,:])))
    temp = dz2 * A_W3[0]  # shape (256,)
    temp = A_W2.T @ temp  # (256,)
    temp = dz1 * temp
    grad = A_W1.T @ temp  # (16,)
    return grad

# Gradient ascent
x = np.random.default_rng(0).uniform(-1, 1, 16)
best_z = -np.inf
best_x = x
lr = 0.1
for step in range(1000):
    z = forward_z3_0(x)
    if z > best_z:
        best_z = z
        best_x = x
    grad = grad_z3_0(x)
    x = x + lr * grad
    x = np.clip(x, -1, 1)
    lr *= 0.999
print(f"Max z3_0 found: {best_z}")
print(f"at x: {best_x}")

# Also compute y_A and y_B at best_x
def forward_A(x):
    z1 = x @ A_W1.T + A_b1; h1 = np.maximum(0, z1)
    z2 = h1 @ A_W2.T + A_b2; h2 = np.maximum(0, z2)
    z3 = h2 @ A_W3.T + A_b3; h3 = np.maximum(0, z3)
    y = h3 @ A_W4.T + A_b4
    return y[0]
def forward_B(x):
    z1 = x @ B_W1.T + B_b1; h1 = np.maximum(0, z1)
    z2 = h1 @ B_W2.T + B_b2; h2 = np.maximum(0, z2)
    z3 = h2 @ B_W3.T + B_b3; h3 = np.maximum(0, z3)
    y = h3 @ B_W4.T + B_b4
    return y[0]

yA = forward_A(best_x)
yB = forward_B(best_x)
print(f"yA: {yA}, yB: {yB}, diff: {yA - yB}")
