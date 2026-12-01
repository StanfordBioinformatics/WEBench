# WHY: Compute gradient of yA - yB at many random points to see if it's ever non-zero.
import numpy as np

A_W1 = W['A_W1']; A_b1 = W['A_b1']; A_W2 = W['A_W2']; A_b2 = W['A_b2']
A_W3 = W['A_W3']; A_b3 = W['A_b3']; A_W4 = W['A_W4']; A_b4 = W['A_b4']
B_W1 = W['B_W1']; B_b1 = W['B_b1']; B_W2 = W['B_W2']; B_b2 = W['B_b2']
B_W3 = W['B_W3']; B_b3 = W['B_b3']; B_W4 = W['B_W4']; B_b4 = W['B_b4']

def grad(W1,b1,W2,b2,W3,b3,W4,b4,x):
    z1 = x @ W1.T + b1
    h1 = np.maximum(0, z1)
    J1 = (z1 > 0).astype(float)
    z2 = h1 @ W2.T + b2
    h2 = np.maximum(0, z2)
    J2 = (z2 > 0).astype(float)
    z3 = h2 @ W3.T + b3
    h3 = np.maximum(0, z3)
    J3 = (z3 > 0).astype(float)
    # dy/dx = W4 @ diag(J3) @ W3 @ diag(J2) @ W2 @ diag(J1) @ W1
    g = W4 @ np.diag(J3) @ W3 @ np.diag(J2) @ W2 @ np.diag(J1) @ W1
    return g[0]

np.random.seed(0)
nonzero_grad = False
for _ in range(100):
    x = np.random.uniform(-1, 1, 16)
    gA = grad(A_W1,A_b1,A_W2,A_b2,A_W3,A_b3,A_W4,A_b4,x)
    gB = grad(B_W1,B_b1,B_W2,B_b2,B_W3,B_b3,B_W4,B_b4,x)
    g_diff = gA - gB
    if np.linalg.norm(g_diff) > 1e-10:
        print(f"Non-zero gradient diff! norm={np.linalg.norm(g_diff)}")
        nonzero_grad = True
        break
if not nonzero_grad:
    print("All 100 random points had zero gradient difference.")
